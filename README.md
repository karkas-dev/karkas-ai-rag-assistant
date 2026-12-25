# 🧠 Karkas AI RAG Assistant

Компактный API-ассистент для ответов по вашей базе знаний (**FastAPI + RAG + любой OpenAI-совместимый LLM**).

## Возможности
- Поиск релевантных фрагментов по базе документов (`/ask`)
- Добавление новых документов на лету (`/documents`)
- Работает даже без API-ключа в режиме `local_retrieval`, а с `OPENAI_API_KEY` отвечает через LLM

## Запуск
```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

---
Сделано в **[Karkas](https://karkas-dev.github.io)** · Telegram: [@ne_dosyp](https://t.me/ne_dosyp)
