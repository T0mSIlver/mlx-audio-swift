# Voxtral Mini 4B Realtime

Voxtral Mini 4B Realtime 2602 is a multilingual, realtime speech-transcription model. It supports 13 languages and outperforms existing open-source baselines across a range of tasks, making it ideal for applications like voice assistants and live subtitling.

## Supported Models

[mlx-community/Voxtral-Mini-4B-Realtime-2602-fp16](https://huggingface.co/mlx-community/Voxtral-Mini-4B-Realtime-2602-fp16)
[mlx-community/Voxtral-Mini-4B-Realtime-2602-6bit](https://huggingface.co/mlx-community/Voxtral-Mini-4B-Realtime-2602-6bit)
[mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit](https://huggingface.co/mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit)

## Swift Example

```swift
import MLXAudioCore
import MLXAudioSTT

let (_, audio) = try loadAudioArray(from: audioURL)

let model = try await VoxtralRealtimeModel.fromPretrained("mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit")
let output = model.generate(audio: audio)
print(output.text)
```

## Streaming Example

```swift
for try await event in model.generateStream(audio: audio) {
    switch event {
    case .token(let token):
        print(token, terminator: "")
    case .result(let result):
        print("\nFinal text: \(result.text)")
    case .info:
        break
    }
}
```

## Prefix-List Term Biasing and Low-Latency Word Nudge

Online streaming sessions (`makeStreamSession`) and offline `generate` / `generateStream` accept
optional prefix-list term biasing (`prefixTokenIds`) and greedy word nudging (`wordNudge`, for
80 ms checkpoints):

```swift
let prefixIds = model.encodePrefixTerms(["Voxtral", "MLXAudioSTT", "GPT-4o"])
let session = model.makeStreamSession(
    transcriptionDelayMs: 80,
    prefixTokenIds: prefixIds,
    wordNudge: VoxtralRealtimeWordNudge(windowSize: 12, threshold: 0.5, wordBonus: 0.0)
)
// Extra 32-token-aligned silence-prefixed slots added when prefixIds.count > config.nLeftPadTokens.
let extraSlots = session.prefixExtraTokens
```
