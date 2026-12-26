### New APIs

- **Models from a file descriptor or memory** (#418, experimental): `WhisperEngine`, `LlamaEngine` and `LlamaModel` load from a `ModelSource`: a path, a byte range of an open file descriptor, or a `ByteArray`. On Android, `AssetFileDescriptor.toModelSource()` and `ParcelFileDescriptor.toModelSource()` load an uncompressed asset or a picked document without copying it to a file first.
- **Header inspection of the same sources** (#418, experimental, `:kggml-model-manager`): `ModelInspector.inspect(ModelSource)`.
