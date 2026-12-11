import asyncio
import html
import io
import os

from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart
from aiogram.types import Message
from dotenv import load_dotenv

from analyzer import EducationalMaterialAnalyzer

load_dotenv()

BOT_TOKEN = os.getenv("BOT_TOKEN")
if not BOT_TOKEN:
    raise RuntimeError("Не задано BOT_TOKEN у файлі .env або змінних оточення.")

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()
analyzer = EducationalMaterialAnalyzer()


def format_analysis_response(result: dict) -> str:
    quality = result.get("quality", {})
    warnings = quality.get("warnings", [])

    q_lines = [
        f"• Роздільна здатність: <code>{html.escape(str(quality.get('resolution', '—')))}</code>",
        f"• Орієнтація: <code>{html.escape(str(quality.get('orientation', '—')))}</code>",
        f"• Різкість (Laplacian): <code>{quality.get('sharpness_score', '—')}</code>",
        f"• Яскравість: <code>{quality.get('brightness_score', '—')}</code>",
    ]
    if warnings:
        q_lines.append("⚠️ Зауваження:")
        for w in warnings:
            q_lines.append(f"  — {html.escape(w)}")
    else:
        q_lines.append("✅ Фото чітке та придатне для читання")

    if result.get("status") != "ok":
        msg = html.escape(result.get("message", "Модель ще не навчена."))
        return (
            f"<b>⚠️ Статус:</b> {msg}\n\n"
            f"<b>Технічний аналіз фото:</b>\n" + "\n".join(q_lines)
        )

    label = html.escape(str(result["predicted_label"]))
    confidence = result["confidence"]

    probs_lines = []
    for item in result.get("all_probabilities", []):
        item_label = html.escape(str(item["label"]))
        probs_lines.append(f"• {item_label}: <b>{item['confidence']}%</b>")

    return (
        f"<b>📌 Категорія:</b> {label} (<b>{confidence}%</b>)\n\n"
        f"<b>Ймовірності по класах:</b>\n" + "\n".join(probs_lines) + "\n\n"
        f"<b>Технічний аналіз фото:</b>\n" + "\n".join(q_lines)
    )


@dp.message(CommandStart())
async def cmd_start(message: Message):
    await message.answer(
        "Привіт! Скинь сюди фотографію навчального матеріалу "
        "(конспекту, сторінки підручника, слайда, схеми чи формул) — "
        "я визначу тип матеріалу та оціню якість знімка."
    )


@dp.message(F.photo)
async def handle_photo(message: Message):
    status_msg = await message.answer("⏳ Аналізую фото...")

    try:
        # Найбільша за розміром версія фото в повідомленні
        largest_photo = message.photo[-1]
        buffer = io.BytesIO()
        await bot.download(largest_photo, destination=buffer)
        image_bytes = buffer.getvalue()

        # Інференс і OpenCV-аналіз у thread pool, щоб не блокувати event loop бота
        result = await asyncio.to_thread(analyzer.analyze, image_bytes)
        text = format_analysis_response(result)

        await status_msg.edit_text(text, parse_mode="HTML")
    except Exception as e:
        await status_msg.edit_text(
            f"❌ Помилка під час аналізу: <code>{html.escape(str(e))}</code>",
            parse_mode="HTML",
        )


@dp.message()
async def handle_other(message: Message):
    await message.answer("Надішли, будь ласка, саме <b>фотографію</b> (не документ/файл).", parse_mode="HTML")


async def main():
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())