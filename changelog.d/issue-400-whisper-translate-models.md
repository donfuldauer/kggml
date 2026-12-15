### Fixes

- **`translate = true` on an English-only Whisper model is rejected** (#400): whisper.cpp only translates with multilingual models, so on a `.en` model the option was silently ignored and the call returned an English transcript. `transcribe` and `transcribeStream` now throw `InvalidInputException` when they are called, before any audio is processed, like a non-English `language` on such a model (#301).
- **Choosing a Whisper model** (#400): the README compares OpenAI's multilingual, `.en` and `large-v3-turbo` models with the distil-whisper models (`distil-large-v3`, `distil-large-v3.5`, MIT), which load unchanged: languages, translation, file sizes, peak RAM and where to download them. The `TranscriptionOptions.translate` KDoc says which models translate.

### Upgrading

- `TranscriptionOptions(translate = true)` on an English-only (`.en`) Whisper model now throws `InvalidInputException` from `WhisperEngine.transcribe` / `transcribeStream` (#400), where it used to be ignored. Check `WhisperEngine.isMultilingual` before asking for a translation, or drop the option for English-only models.
