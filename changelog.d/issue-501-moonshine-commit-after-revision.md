### Fixes

- **Moonshine streams keep committing after a revision** (#501): when Moonshine revised text it had already committed
  (a comma, a capital), `TranscribeEngine.transcribeStream` stopped emitting `CommittedSegment` events until the stream
  or VAD turn ended and reported the rest only as `PartialHypothesis`. The committed text now keeps growing with the
  words the model has settled on after it; text already committed is still never rewritten.
