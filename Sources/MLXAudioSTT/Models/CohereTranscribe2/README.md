# Cohere Transcribe 2

Swift support for Cohere Transcribe 2 and Nano (`cohere_asr_v2`) in `MLXAudioSTT`,
including word timestamps and clean/verbatim transcription. It differs from
[Cohere Transcribe 03-2026](../CohereTranscribe/README.md): the Conformer encoder uses RoPE and
RMSNorm, and the decoder has grouped-query self-attention, with q/k RMSNorm throughout.

## Checkpoints

Both original Cohere checkpoints and converted MLX checkpoints can be loaded:

- [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2B)
- [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (450M)
- [`nativ-community/cohere-transcribe-2.0-8bit`](https://huggingface.co/nativ-community/cohere-transcribe-2.0-8bit)
- [`nativ-community/cohere-transcribe-2.0-nano-8bit`](https://huggingface.co/nativ-community/cohere-transcribe-2.0-nano-8bit)

The Nativ Community variants use suffixes `bf16`, `4bit`, `5bit`, `6bit`, and `8bit`.
The two alignment heads remain in float32 for every precision.

Languages: ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh, or `auto` (the default).

## Swift

```swift
import MLXAudioCore
import MLXAudioSTT

let (_, audio) = try loadAudioArray(from: audioURL, sampleRate: 16000)
let model = try await CohereTranscribe2Model.fromPretrained(
    "nativ-community/cohere-transcribe-2.0-nano-8bit")
let parameters = STTGenerateParameters(maxTokens: 1024, temperature: 0, language: "en")
let options = CohereTranscribe2Options(
    transcriptMode: .clean,
    wordTimestamps: true,
    contextTerms: ["Voxtral", "MLXAudioSTT", "GPT-4o"]
)
let output = try model.generate(audio: audio, generationParameters: parameters, options: options)
print(output.text)
for segment in output.segments ?? [] {
    for word in segment["words"] as? [[String: Any]] ?? [] {
        print(word["word"]!, word["start"]!, word["end"]!)
    }
}
```

`STT.loadModel(modelRepo:)` selects this model from the checkpoint's `model_type`.
It accepts a repository ID or a local checkpoint directory.
The standard `generate` method uses verbatim text with timestamps disabled.
The model-specific overload above throws errors for invalid input or impossible alignment.
It throws `CancellationError` when cancelled. The nonthrowing protocol method returns an
empty result on cancellation. Audio shorter than one 10 ms feature frame produces an empty transcript.

`generateStream(audio:generationParameters:options:)` accepts the same controls. It streams
tokens for an explicit language and for the first chunk in `auto` mode. For longer recordings
in `auto` mode, it emits the remaining chunks together once the entire transcript determines
their separator, matching Python. The final result contains all segments and word times.

## CLI

Build with the repository's precise Metal configuration:

```sh
xcodebuild build -scheme mlx-audio-swift-stt -configuration Release \
  -destination 'platform=macOS' -xcconfig Config/MLX.xcconfig
```

The settings must also reach `mlx-swift` when embedding the model in an Xcode app.
Xcode's default fast math can change BF16 encoder outputs and word boundaries.
For Python comparisons, use the same checkpoint, MLX version, 16 kHz audio,
explicit language, transcript mode, and greedy decoding (`temperature: 0`).

```sh
mlx-audio-swift-stt \
  --model nativ-community/cohere-transcribe-2.0-nano-8bit \
  --audio recording.wav --output-path transcript --format json \
  --language en --transcript-mode clean --word-timestamps
```

Add `--stream` to print text while decoding. The controls are also accepted in
`--gen-kwargs '{"transcript_mode":"clean","word_timestamps":true}'`.
JSON output preserves `segments[].words[]` with `word`, `text`, `start`, and `end` fields.
SRT and VTT use chunk-level segments.

## Audio and alignment

- Waveform arrays default to 16 kHz. Set `CohereTranscribe2Options(inputSampleRate:)` to
  resample other rates using the Python frontend's Kaiser filter. Both channels-last audio and channels-first audio with up to eight
  channels are downmixed to mono. The CLI resamples input files automatically.
- Audio longer than 35 s is cut at the quietest 0.1 s in the 5 s before each 35 s mark.
  `maxTokens` applies to each chunk. Chunk text joins without spaces for Chinese and Japanese.
  In `auto` mode, the majority script across the full recording determines the separator for every chunk.
- Word times are seconds from the beginning of the complete recording, including across chunks.
  They combine CTC alignment with the model's word-boundary head.
- Use `.verbatim` to retain the model's verbatim transcription style, or `.clean` for its clean
  transcription prompt. Both modes support timestamps and automatic language detection.
- Supply domain vocabulary or prompt context via `CohereTranscribe2Options(context:)` or
  `CohereTranscribe2Options(contextTerms:maxContextTokens:)` (mutually exclusive). Context tokens
  are spliced between `<|startofcontext|>` and `<|startoftranscript|>` for every chunk.
  `encodeContextTerms(_:maxTokens:)` deduplicates terms by lowercased alphanumeric characters and
  packs comma-separated entries without splitting mid-term.
- Timestamp requests fail explicitly if the checkpoint lacks alignment heads.
