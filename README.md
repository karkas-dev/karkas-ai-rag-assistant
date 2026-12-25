<div align="center">
  <img src="assets/cover.svg" alt="Karkas AI RAG Assistant" width="100%" />
</div>

<p align="center">
  <img src="https://img.shields.io/badge/FastAPI-RAG_Engine-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/LLM-OpenAI_Compatible-FF7A2F?style=for-the-badge" alt="LLM" />
</p>

## AI-ассистент по базе знаний (RAG + Web Chat UI)

Полноценный сервис вопросов-ответов по вашим документам с **интерактивным тёмным веб-чатом** в стиле Karkas. Работает сразу «из коробки» в режиме локального **TF-IDF cosine RAG**, а при указании `OPENAI_API_KEY` переключается на генерацию ответов через любой OpenAI-совместимый LLM.

```mermaid
flowchart LR
  Doc["Markdown / FAQ"] --> Chunk["Chunking"]
  Chunk --> Idx["TF-IDF Index"]
  Q["Вопрос (Web Chat / API)"] --> Idx
  Idx --> Ctx["Top-K + Score"]
  Ctx --> LLM["LLM или Local RAG"]
```

### Запуск
```bash
pip install -r requirements.txt
uvicorn app:app --reload
# Откройте http://127.0.0.1:8000
```

---
<div align="center">
  <img src="assets/preview.webp" alt="AI RAG visual" width="72%" />
  <br />
  <sub>Сделано в <a href="https://karkas-dev.github.io"><b>Karkas</b></a> · <a href="https://t.me/ne_dosyp">@ne_dosyp</a></sub>
</div>
