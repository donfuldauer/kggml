### New APIs

- **Language detection** (#301, experimental): `WhisperEngine.detectLanguage(samples)` (float or 16-bit PCM, any
  sample rate) returns a `LanguageDetection`: the most likely language and the probability of every language the model
  supports (`LanguageProbability`, most likely first). It runs one encoder pass and one decoder step over the first
  30 s, is serialized with transcriptions and is cancelled like them.
- **The language of a transcription** (#301, experimental): `TranscriptionResult.language` is the language the
  transcription decoded with, and `languageProbability` its detection probability when `language` was `"auto"` (or
  `null` on a multilingual model). `WhisperEngine.isMultilingual` and `supportedLanguages` describe the loaded model.
- `TranscriptionOptions.language` also accepts whisper's English language names and any letter case (`"German"`,
  `"DE"`); the result reports the code (`"de"`) (#301).

### Fixes

- A language the model has no token for (`"yue"` on a model before large-v3) is rejected with
  `InvalidInputException` instead of being decoded with an unrelated special token (#301).
- An unsupported language now fails `transcribeStream` when it is called, before any audio is collected, instead of at
  the first decode (#301).
- With `language = "auto"` in a stream, partial hypotheses reuse the language of the last finished turn instead of
  detecting it again at every step (#301).

### Upgrading

- On an English-only (`.en`) model, `TranscriptionOptions(language = ...)` with any language other than English (or
  `"auto"`) now throws `InvalidInputException` (#301). Until now such calls were silently transcribed as English; pass
  `"en"`, `"auto"` or `null`, or load a multilingual model.
- `TranscriptionOptions.language` is checked against the loaded model when `transcribe` / `transcribeStream` is called
  (#301): an unknown language throws `InvalidInputException` there, before any native work.
