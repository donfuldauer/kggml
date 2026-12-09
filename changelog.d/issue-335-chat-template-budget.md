### Security

- **Chat templates run under an execution budget** (#335): the Jinja engine that renders a model's chat template now
  meters its work (execution steps, string bytes, list / dict entries and a deadline of 10 seconds, longer for long
  conversations) while `LlamaEngine.chat` / `chatText` / `formatChat` load and render it. A template from an untrusted
  GGUF that loops for too long or builds huge values fails with `InvalidInputException` ("the chat template exceeded
  its execution budget ...") instead of holding the engine thread, which cancelling could not interrupt. The limits
  are far above what real templates use and grow with the conversation, so ordinary chats are unaffected. Chat
  templates are new in this release: no published version is affected.
