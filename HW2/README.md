# ДЗ2 Multimodal: аудиоадаптер к Qwen3-0.6B (трек A)

Автор: Серов Арсений

Структура:
- HW2_multimodal_adapter_Serov_Arseniy.ipynb: ноутбук с решением и сохранёнными выводами
- requirements.txt: версии библиотек

Установка: `pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128`, затем `pip install -r requirements.txt`.

Окружение: Python 3.11.9, torch 2.8.0+cu128, transformers 4.57.6, datasets 4.5.0, bert-score 0.3.13, GPU NVIDIA GeForce RTX 5080 16 ГБ.

Решение: данные AudioCaps (JackyHoCL/AudioCaps-mp3), обучение на 10000 клипах train, валидация на всех 445 клипах validation (по 5 эталонных подписей). Энкодер Whisper small (openai/whisper-small) и Qwen3-0.6B заморожены, обучается только адаптер: LayerNorm на каждый слой, пулинг по времени с шагом 10 (500 кадров в 50 векторов префикса), MLP 768 в 1024 в 1024. Подсказка после префикса `Audio caption:`, Cross Entropy только по токенам подписи (teacher forcing), генерация жадная без эталонов.

Три варианта адаптера с одинаковыми настройками обучения (3 эпохи, AdamW lr 1e-3, косинусное расписание, батч 16, сид 42):
- A1: слой 12, mean pooling
- A2: слой 12, обучаемый conv pooling (меняется только пулинг)
- A3: слои 4, 8, 12, mean pooling (пулинг и длина префикса как в A1)

Итог на validation AudioCaps, BERTScore F1 (roberta-large, rescale_with_baseline, лучший из 5 эталонов):
- A1 (слой 12, mean): P 0.4828, R 0.4449, F1 0.4568
- A2 (слой 12, conv): P 0.4878, R 0.4461, F1 0.4598
- A3 (слои 4+8+12, mean): P 0.5164, R 0.4747, F1 0.4873
- ориентир, чужая подпись из validation: F1 0.2287

Val loss после 3 эпох: A1 2.572, A2 2.520, A3 2.503 (до обучения 6.7 до 7.3).

Запуск: ноутбук выполнен целиком сверху вниз без ошибок (nbclient), около 36 минут на машине автора. Декодированные волны 16 кГц и веса адаптеров пишутся в папку cache/ рядом с ноутбуком. Датасет AudioCaps (около 2 ГБ), Qwen3-0.6B, Whisper small и roberta-large для BERTScore скачиваются автоматически.
