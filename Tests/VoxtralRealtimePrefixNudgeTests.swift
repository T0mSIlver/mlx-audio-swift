import Foundation
import MLX
import MLXAudioCore
import MLXNN
import Testing

@testable import MLXAudioSTT

struct VoxtralRealtimePrefixNudgeTests {
    private static let samplesPerToken = 1280
    private static let chunkSizes = [1600, 173, 27200, 1, 999, 7680]

    private static func sweep(_ count: Int) -> [Float] {
        (0..<count).map { i in
            let t = Float(i) / 16000
            return 0.5 * sin(2 * .pi * (200 + 1500 * t) * t) + 0.25 * sin(2 * .pi * 45 * t)
        }
    }

    private static func chunked(_ samples: [Float]) -> [[Float]] {
        var chunks: [[Float]] = []
        var idx = 0
        var sizeIdx = 0
        while idx < samples.count {
            let end = min(idx + chunkSizes[sizeIdx % chunkSizes.count], samples.count)
            chunks.append(Array(samples[idx..<end]))
            idx = end
            sizeIdx += 1
        }
        return chunks
    }

    @Test func configDecodesStreamingWordTokenIdDefaultAndOverride() throws {
        let defaultConfig = try JSONDecoder().decode(
            VoxtralRealtimeConfig.self,
            from: Data(#"{"model_type":"voxtral_realtime"}"#.utf8)
        )
        #expect(defaultConfig.streamingWordTokenId == 33)
        #expect(defaultConfig.streamingPadTokenId == 32)

        let customConfig = try JSONDecoder().decode(
            VoxtralRealtimeConfig.self,
            from: Data(#"{"model_type":"voxtral_realtime","streaming_pad_token_id":2,"streaming_word_token_id":3}"#.utf8)
        )
        #expect(customConfig.streamingPadTokenId == 2)
        #expect(customConfig.streamingWordTokenId == 3)
    }

    @Test func wordNudgeStateMatchesFastNudgeWindowThresholdAndReset() {
        let nudge = VoxtralRealtimeWordNudge(windowSize: 3, threshold: 0.5, wordBonus: 0.0)
        var state = VoxtralRealtimeWordNudgeState(config: nudge, padTokenId: 32, wordTokenId: 33)

        // Frame 0: sum = 0.20 < 0.50 -> stays pad
        #expect(state.selectToken(argmaxToken: 32, wordProbability: 0.20) == 32)
        // Frame 1: sum = 0.35 < 0.50 -> stays pad
        #expect(state.selectToken(argmaxToken: 32, wordProbability: 0.15) == 32)
        // Frame 2: sum = 0.45 < 0.50 -> stays pad
        #expect(state.selectToken(argmaxToken: 32, wordProbability: 0.10) == 32)
        // Frame 3: evicts frame 0 (0.20), writes 0.18 -> sum = 0.15 + 0.10 + 0.18 = 0.43 < 0.50
        #expect(state.selectToken(argmaxToken: 32, wordProbability: 0.18) == 32)
        // Frame 4: evicts frame 1 (0.15), writes 0.25 -> sum = 0.10 + 0.18 + 0.25 = 0.53 >= 0.50 -> forces word!
        #expect(state.selectToken(argmaxToken: 32, wordProbability: 0.25) == 33)

        // Ring buffer must have been zeroed after forcing wordTokenId.
        #expect(state.selectToken(argmaxToken: 32, wordProbability: 0.49) == 32)

        // Non-pad argmax (e.g. text token 1500) is NOT overridden and resets the ring buffer.
        #expect(state.selectToken(argmaxToken: 1500, wordProbability: 0.40) == 1500)
        #expect(state.selectToken(argmaxToken: 32, wordProbability: 0.40) == 32)

        // EOS argmax is NOT overridden even when sum >= threshold.
        #expect(state.selectToken(argmaxToken: 2, wordProbability: 0.45) == 2)
        #expect(state.selectToken(argmaxToken: 32, wordProbability: 0.45) == 32)

        // Window size 0 never triggers rolling threshold.
        var noWindow = VoxtralRealtimeWordNudgeState(
            config: VoxtralRealtimeWordNudge(windowSize: 0, threshold: 0.1, wordBonus: 0.0),
            padTokenId: 32,
            wordTokenId: 33
        )
        #expect(noWindow.selectToken(argmaxToken: 32, wordProbability: 0.99) == 32)
    }

    @Test func evalStepPredictionAppliesWordBonusAndLogSumExpProbability() throws {
        let fixtureDir = try Self.makeFixture(nLeftPadTokens: 4, streamingWordTokenId: 3)
        defer { try? FileManager.default.removeItem(at: fixtureDir) }
        let model = try VoxtralRealtimeModel.fromDirectory(fixtureDir)

        // Logits peak at pad token (2); word token (3) is below pad until wordBonus is applied.
        let logits = MLXArray([Float(0.0), 0.0, 2.0, 1.5, 0.0, 0.0, 0.0, 0.0])

        // Without nudge: picks pad token 2.
        var noState: VoxtralRealtimeWordNudgeState? = nil
        let basePred = model.evalStepPrediction(logits, temperature: 0, wordNudge: nil)
        #expect(model.readStepToken(basePred, temperature: 0, nudgeState: &noState) == 2)

        // With wordBonus = 0.6 (windowSize = 0): logits[3] becomes 2.1 > 2.0 -> picks word token 3,
        // without mutating the caller's logits array.
        let bonusOnly = VoxtralRealtimeWordNudge(windowSize: 0, threshold: 10.0, wordBonus: 0.6)
        var bonusState: VoxtralRealtimeWordNudgeState? = VoxtralRealtimeWordNudgeState(
            config: bonusOnly, padTokenId: 2, wordTokenId: 3)
        let bonusPred = model.evalStepPrediction(logits, temperature: 0, wordNudge: bonusOnly)
        #expect(model.readStepToken(bonusPred, temperature: 0, nudgeState: &bonusState) == 3)
        #expect(logits[3].item(Float.self) == 1.5)

        // With windowSize = 3, threshold = 0.5, wordBonus = 0.0:
        // softmax(logits)[3] ≈ exp(1.5) / (6 + exp(2.0) + exp(1.5)) ≈ 0.2508 -> triggers on step 2 (sum ≈ 0.5016).
        let windowNudge = VoxtralRealtimeWordNudge(windowSize: 3, threshold: 0.5, wordBonus: 0.0)
        var windowState: VoxtralRealtimeWordNudgeState? = VoxtralRealtimeWordNudgeState(
            config: windowNudge, padTokenId: 2, wordTokenId: 3)
        let p1 = model.evalStepPrediction(logits, temperature: 0, wordNudge: windowNudge)
        #expect(model.readStepToken(p1, temperature: 0, nudgeState: &windowState) == 2)
        let p2 = model.evalStepPrediction(logits, temperature: 0, wordNudge: windowNudge)
        #expect(model.readStepToken(p2, temperature: 0, nudgeState: &windowState) == 3)
        // Reset after trigger: next step goes back to pad.
        let p3 = model.evalStepPrediction(logits, temperature: 0, wordNudge: windowNudge)
        #expect(model.readStepToken(p3, temperature: 0, nudgeState: &windowState) == 2)
    }

    @Test func encodePrefixTermsMatchesTekkenConventionDedupAndBudget() throws {
        // Vocab (nSpecial = 10): single-byte tokens covering ASCII so TekkenTokenizer.encode works cleanly.
        let fixtureDir = try Self.makeTekkenPrefixFixture()
        defer { try? FileManager.default.removeItem(at: fixtureDir) }
        let model = try VoxtralRealtimeModel.fromDirectory(fixtureDir)
        let tekken = try TekkenTokenizer.fromModelDirectory(fixtureDir)

        let comma = tekken.encode(",")
        let encAlpha = tekken.encode(" alpha")
        let encNew = tekken.encode(" new")
        let encYork = tekken.encode(" york")
        let encBeta = tekken.encode(" beta")

        let terms = ["  alpha  ", "", "   ", "alpha", "new  york", "beta", "new  york"]
        let expectedAll = encAlpha + comma + encNew + encYork + comma + encBeta
        #expect(model.encodePrefixTerms(terms, maxSlots: 448) == expectedAll)

        // Stops before exceeding maxSlots without splitting "new york".
        let firstCount = encAlpha.count
        let secondCount = comma.count + encNew.count + encYork.count
        #expect(model.encodePrefixTerms(terms, maxSlots: firstCount + secondCount - 1) == encAlpha)
        #expect(model.encodePrefixTerms(terms, maxSlots: firstCount + secondCount) == encAlpha + comma + encNew + encYork)

        // First term itself larger than maxSlots -> empty (never split mid-term).
        #expect(model.encodePrefixTerms(terms, maxSlots: firstCount - 1).isEmpty)
        #expect(model.encodePrefixTerms(terms, maxSlots: 0).isEmpty)
        #expect(model.encodePrefixTerms(["", "  "], maxSlots: 448).isEmpty)
    }

    @Test func prefixExtraTokensRoundingAndPromptLayout() throws {
        let fixtureDir = try Self.makeFixture(nLeftPadTokens: 32, streamingWordTokenId: 3)
        defer { try? FileManager.default.removeItem(at: fixtureDir) }
        let model = try VoxtralRealtimeModel.fromDirectory(fixtureDir)

        #expect(VoxtralRealtimeModel.prefixExtraTokenCount(prefixCount: 0, leftPadTokens: 32) == 0)
        #expect(VoxtralRealtimeModel.prefixExtraTokenCount(prefixCount: 1, leftPadTokens: 32) == 0)
        #expect(VoxtralRealtimeModel.prefixExtraTokenCount(prefixCount: 32, leftPadTokens: 32) == 0)
        #expect(VoxtralRealtimeModel.prefixExtraTokenCount(prefixCount: 33, leftPadTokens: 32) == 32)
        #expect(VoxtralRealtimeModel.prefixExtraTokenCount(prefixCount: 64, leftPadTokens: 32) == 32)
        #expect(VoxtralRealtimeModel.prefixExtraTokenCount(prefixCount: 65, leftPadTokens: 32) == 64)

        // Empty prefix: exact stock layout [bos] + repeating(pad, nLeft + nDelay).
        let (emptyIds, emptyExtra) = model.buildPromptTokenIds(nDelay: 1, prefixTokenIds: [])
        #expect(emptyExtra == 0)
        #expect(emptyIds == [1] + Array(repeating: 2, count: 33))

        // Prefix <= nLeft: placed at 1..<1+k, remaining slots + trailing nDelay are pad.
        let shortPrefix = [4, 5, 6]
        let (shortIds, shortExtra) = model.buildPromptTokenIds(nDelay: 1, prefixTokenIds: shortPrefix)
        #expect(shortExtra == 0)
        #expect(shortIds.count == 34)
        #expect(shortIds[0] == 1)
        #expect(Array(shortIds[1..<4]) == shortPrefix)
        #expect(Array(shortIds[4..<34]) == Array(repeating: 2, count: 30))

        // Prefix > nLeft (35 tokens): extra == 32, promptLength == 1 + 32 + 1 + 32 == 66.
        let longPrefix = Array(repeating: 5, count: 35)
        let (longIds, longExtra) = model.buildPromptTokenIds(nDelay: 1, prefixTokenIds: longPrefix)
        #expect(longExtra == 32)
        #expect(longIds.count == 66)
        #expect(longIds[0] == 1)
        #expect(Array(longIds[1..<36]) == longPrefix)
        #expect(Array(longIds[36..<66]) == Array(repeating: 2, count: 30))

        // `session.prefixExtraTokens` is immediately visible upon creation.
        let sessionShort = model.makeStreamSession(prefixTokenIds: shortPrefix)
        #expect(sessionShort.prefixExtraTokens == 0)
        let sessionLong = model.makeStreamSession(prefixTokenIds: longPrefix)
        #expect(sessionLong.prefixExtraTokens == 32)
    }

    @Test func streamingMatchesOfflineWithPrefixShortLongAndWordNudge() throws {
        // nLeft = 32 exercises the real SIL_FRAME = 16 silence frame replication and both
        // <= 32 (extra = 0) and > 32 (extra = 32, extra = 64) prefix lengths.
        let fixtureDir = try Self.makeFixture(
            transcriptionDelayMs: 80,
            encoderLayers: 1,
            nLeftPadTokens: 32,
            eosTokenId: 99,
            streamingWordTokenId: 3
        )
        defer { try? FileManager.default.removeItem(at: fixtureDir) }
        let model = try VoxtralRealtimeModel.fromDirectory(fixtureDir)
        let samples = Self.sweep(20_000)
        let params = STTGenerateParameters(maxTokens: 64, temperature: 0.0)

        let prefixCases: [[Int]] = [
            [],
            [4, 5, 6, 7],                             // <= 32 (extra = 0)
            Array(0..<35).map { 4 + ($0 % 4) },       // > 32 (extra = 32)
            Array(0..<70).map { 4 + ($0 % 4) },       // > 64 (extra = 64)
        ]
        let nudges: [VoxtralRealtimeWordNudge?] = [
            nil,
            VoxtralRealtimeWordNudge(windowSize: 4, threshold: 0.35, wordBonus: 0.15),
        ]

        for prefix in prefixCases {
            for nudge in nudges {
                let offline = model.generate(
                    audio: MLXArray(samples),
                    generationParameters: params,
                    transcriptionDelayMs: 80,
                    prefixTokenIds: prefix,
                    wordNudge: nudge
                )

                // Irregular chunk sizes
                let session = model.makeStreamSession(
                    maxTokens: 64,
                    transcriptionDelayMs: 80,
                    prefixTokenIds: prefix,
                    wordNudge: nudge
                )
                for chunk in Self.chunked(samples) {
                    _ = session.step(chunk)
                }
                _ = session.finish()
                #expect(session.text == offline.text)
                #expect(session.tokens.count == offline.generationTokens)

                // Single giant chunk
                let giant = model.makeStreamSession(
                    maxTokens: 64,
                    transcriptionDelayMs: 80,
                    prefixTokenIds: prefix,
                    wordNudge: nudge
                )
                _ = giant.step(samples)
                _ = giant.finish()
                #expect(giant.tokens == session.tokens)
                #expect(giant.text == offline.text)

                // Empty audio finish
                let emptyOffline = model.generate(
                    audio: MLXArray([Float]()),
                    generationParameters: params,
                    transcriptionDelayMs: 80,
                    prefixTokenIds: prefix,
                    wordNudge: nudge
                )
                let emptySession = model.makeStreamSession(
                    maxTokens: 64,
                    transcriptionDelayMs: 80,
                    prefixTokenIds: prefix,
                    wordNudge: nudge
                )
                _ = emptySession.finish()
                #expect(emptySession.text == emptyOffline.text)
                #expect(emptySession.tokens.count == emptyOffline.generationTokens)
            }
        }
    }

    /// Regression test for LVX-130: each newly available 80 ms frame must emit its decoded
    /// token in the SAME `step()` call (not held unread in `pendingPrediction` until the
    /// following step 80 ms later), while remaining bit-identical to offline `generate(...)`.
    @Test func lvx130EmitsTokenInSameStepWithoutOneFrameLag() throws {
        let fixtureDir = try Self.makeFixture(
            transcriptionDelayMs: 80,
            encoderLayers: 0,
            nLeftPadTokens: 4,
            eosTokenId: 99,
            streamingWordTokenId: 3
        )
        defer { try? FileManager.default.removeItem(at: fixtureDir) }
        let model = try VoxtralRealtimeModel.fromDirectory(fixtureDir)

        // Feed 10 exact 80 ms (1280-sample) chunks.
        // nLeft = 4, nDelay = 1 => basePromptLength = 1 + 4 + 1 = 6.
        // With frozenGuardTokens = 1, rawEmitLimit after k 1280-sample chunks is:
        //   realRegion - 1 = (4 + k) - 1 = 3 + k.
        // At k = 3 chunks: rawEmitLimit = 6 == basePromptLength.
        // Before LVX-130 fix: k = 3 prefilled and emitted 0 tokens; k = 4 emitted 1 token (80 ms late!).
        // After LVX-130 fix:  k = 3 prefills and IMMEDIATELY emits token 0; every subsequent
        // 80 ms chunk emits 1 token in the SAME step (total k - 2 tokens emitted after k chunks).
        let chunkCount = 10
        let allSamples = Self.sweep(chunkCount * Self.samplesPerToken)

        for prefix in [[], Array(repeating: 5, count: 6)] {
            let session = model.makeStreamSession(
                maxTokens: 64,
                transcriptionDelayMs: 80,
                prefixTokenIds: prefix
            )
            var perStepCounts: [Int] = []
            for k in 0..<chunkCount {
                let start = k * Self.samplesPerToken
                let chunk = Array(allSamples[start..<(start + Self.samplesPerToken)])
                let delta = session.step(chunk)
                perStepCounts.append(delta.tokenIds.count)
            }

            // Chunks 0, 1 (k=1,2): rawEmitLimit = 4, 5 < 6 (not yet enough frames to prefill).
            // Chunk 2 (k=3): rawEmitLimit = 6 == basePromptLength -> prefills AND emits 1 token immediately!
            // Chunks 3..9 (k=4..10): each 80 ms frame advances by 1 adapter row and emits 1 token in the SAME step!
            #expect(perStepCounts[0] == 0)
            #expect(perStepCounts[1] == 0)
            for idx in 2..<chunkCount {
                #expect(perStepCounts[idx] == 1, "expected 1 token emitted in step \(idx), got \(perStepCounts[idx])")
            }

            _ = session.finish()
            let offline = model.generate(
                audio: MLXArray(allSamples),
                generationParameters: STTGenerateParameters(maxTokens: 64, temperature: 0.0),
                transcriptionDelayMs: 80,
                prefixTokenIds: prefix
            )
            #expect(session.text == offline.text)
            #expect(session.tokens.count == offline.generationTokens)
        }
    }

    @Test func generateStreamMatchesGenerateWithPrefixAndWordNudge() async throws {
        let fixtureDir = try Self.makeFixture(
            transcriptionDelayMs: 80,
            encoderLayers: 0,
            nLeftPadTokens: 32,
            eosTokenId: 99,
            streamingWordTokenId: 3
        )
        defer { try? FileManager.default.removeItem(at: fixtureDir) }
        let model = try VoxtralRealtimeModel.fromDirectory(fixtureDir)
        let samples = Self.sweep(16_000)
        let prefix = Array(0..<35).map { 4 + ($0 % 4) }
        let nudge = VoxtralRealtimeWordNudge(windowSize: 4, threshold: 0.35, wordBonus: 0.2)
        let params = STTGenerateParameters(maxTokens: 32, temperature: 0.0)

        let offline = model.generate(
            audio: MLXArray(samples),
            generationParameters: params,
            transcriptionDelayMs: 80,
            prefixTokenIds: prefix,
            wordNudge: nudge
        )
        var joined = ""
        var streamedResult: STTOutput?
        for try await event in model.generateStream(
            audio: MLXArray(samples),
            generationParameters: params,
            transcriptionDelayMs: 80,
            prefixTokenIds: prefix,
            wordNudge: nudge
        ) {
            switch event {
            case .token(let delta): joined += delta
            case .result(let out): streamedResult = out
            case .info: break
            }
        }
        #expect(streamedResult?.text == offline.text)
        #expect(streamedResult?.promptTokens == offline.promptTokens)
        #expect(streamedResult?.generationTokens == offline.generationTokens)
        #expect(joined.trimmingCharacters(in: .whitespacesAndNewlines) == offline.text)
    }

    // MARK: - Test fixtures

    private static func makeFixture(
        transcriptionDelayMs: Int = 0,
        encoderLayers: Int = 0,
        nLeftPadTokens: Int = 1,
        eosTokenId: Int = 0,
        streamingWordTokenId: Int = 3
    ) throws -> URL {
        let fixtureDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxtral-prefix-nudge-fixture-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: fixtureDir, withIntermediateDirectories: true)

        let configJSON = """
        {
          "model_type": "voxtral_realtime",
          "encoder_args": {
            "dim": 16, "n_layers": \(encoderLayers), "n_heads": 2, "head_dim": 8, "hidden_dim": 32,
            "n_kv_heads": 2, "norm_eps": 1e-5, "rope_theta": 1000000,
            "sliding_window": 64, "causal": true, "use_biases": true, "downsample_factor": 4
          },
          "decoder": {
            "dim": 16, "n_layers": 1, "n_heads": 2, "n_kv_heads": 2, "head_dim": 8,
            "hidden_dim": 32, "vocab_size": 8, "norm_eps": 1e-5, "rope_theta": 1000000,
            "sliding_window": 128, "tied_embeddings": true,
            "ada_rms_norm_t_cond": false, "ada_rms_norm_t_cond_dim": 4
          },
          "audio_encoding_args": {
            "sampling_rate": 16000, "frame_rate": 12.5, "num_mel_bins": 128,
            "hop_length": 160, "window_size": 400, "global_log_mel_max": 1.5
          },
          "transcription_delay_ms": \(transcriptionDelayMs),
          "bos_token_id": 1,
          "eos_token_id": \(eosTokenId),
          "streaming_pad_token_id": 2,
          "streaming_word_token_id": \(streamingWordTokenId),
          "n_left_pad_tokens": \(nLeftPadTokens)
        }
        """
        try configJSON.write(
            to: fixtureDir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)

        let vocabBytes: [[UInt8]] = (0..<8).map { [UInt8(ascii: "a") + UInt8($0)] }
        let vocabJSON = vocabBytes
            .map { #"{"token_bytes":"\#(Data($0).base64EncodedString())"}"# }
            .joined(separator: ",")
        let tekkenJSON = """
        {
          "vocab": [\(vocabJSON)],
          "config":{"default_num_special_tokens":0},"special_tokens":[]
        }
        """
        try tekkenJSON.write(
            to: fixtureDir.appendingPathComponent("tekken.json"), atomically: true, encoding: .utf8)

        try withRandomState(MLXRandom.RandomState(seed: 19)) {
            var weights: [String: MLXArray] = [
                "encoder.conv_layers_0_conv.conv.weight": MLXRandom.normal([16, 3, 128]) * 0.2,
                "encoder.conv_layers_0_conv.conv.bias": MLXRandom.normal([16]) * 0.1,
                "encoder.conv_layers_1_conv.conv.weight": MLXRandom.normal([16, 3, 16]) * 0.2,
                "encoder.conv_layers_1_conv.conv.bias": MLXRandom.normal([16]) * 0.1,
                "encoder.transformer_norm.weight": MLXArray.ones([16], type: Float.self),
                "encoder.audio_language_projection_0.weight": MLXRandom.normal([16, 64]) * 0.2,
                "encoder.audio_language_projection_2.weight": MLXRandom.normal([16, 16]) * 0.2,
                "decoder.tok_embeddings.weight": MLXRandom.normal([8, 16]) * 0.5,
                "decoder.norm.weight": MLXArray.ones([16], type: Float.self),
                "decoder.layers.0.attention_norm.weight": MLXArray.ones([16], type: Float.self),
                "decoder.layers.0.attention.wq.weight": MLXRandom.normal([16, 16]) * 0.2,
                "decoder.layers.0.attention.wk.weight": MLXRandom.normal([16, 16]) * 0.2,
                "decoder.layers.0.attention.wv.weight": MLXRandom.normal([16, 16]) * 0.2,
                "decoder.layers.0.attention.wo.weight": MLXRandom.normal([16, 16]) * 0.2,
                "decoder.layers.0.ffn_norm.weight": MLXArray.ones([16], type: Float.self),
                "decoder.layers.0.feed_forward_w1.weight": MLXRandom.normal([32, 16]) * 0.2,
                "decoder.layers.0.feed_forward_w2.weight": MLXRandom.normal([16, 32]) * 0.2,
                "decoder.layers.0.feed_forward_w3.weight": MLXRandom.normal([32, 16]) * 0.2,
            ]
            if encoderLayers == 1 {
                let layer = "encoder.transformer_layers.0"
                weights["\(layer).attention_norm.weight"] = MLXArray.ones([16], type: Float.self)
                weights["\(layer).attention.wq.weight"] = MLXRandom.normal([16, 16]) * 0.2
                weights["\(layer).attention.wq.bias"] = MLXRandom.normal([16]) * 0.1
                weights["\(layer).attention.wk.weight"] = MLXRandom.normal([16, 16]) * 0.2
                weights["\(layer).attention.wv.weight"] = MLXRandom.normal([16, 16]) * 0.2
                weights["\(layer).attention.wv.bias"] = MLXRandom.normal([16]) * 0.1
                weights["\(layer).attention.wo.weight"] = MLXRandom.normal([16, 16]) * 0.2
                weights["\(layer).attention.wo.bias"] = MLXRandom.normal([16]) * 0.1
                weights["\(layer).ffn_norm.weight"] = MLXArray.ones([16], type: Float.self)
                weights["\(layer).feed_forward_w1.weight"] = MLXRandom.normal([32, 16]) * 0.2
                weights["\(layer).feed_forward_w3.weight"] = MLXRandom.normal([32, 16]) * 0.2
                weights["\(layer).feed_forward_w2.weight"] = MLXRandom.normal([16, 32]) * 0.2
                weights["\(layer).feed_forward_w2.bias"] = MLXRandom.normal([16]) * 0.1
            }
            try MLX.save(arrays: weights, url: fixtureDir.appendingPathComponent("model.safetensors"))
        }
        return fixtureDir
    }

    private static func makeTekkenPrefixFixture() throws -> URL {
        let fixtureDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxtral-tekken-prefix-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: fixtureDir, withIntermediateDirectories: true)

        let configJSON = """
        {
          "model_type": "voxtral_realtime",
          "encoder_args": {
            "dim": 16, "n_layers": 0, "n_heads": 2, "head_dim": 8, "hidden_dim": 32,
            "n_kv_heads": 2, "norm_eps": 1e-5, "rope_theta": 1000000,
            "sliding_window": 64, "causal": true, "use_biases": true, "downsample_factor": 4
          },
          "decoder": {
            "dim": 16, "n_layers": 0, "n_heads": 2, "n_kv_heads": 2, "head_dim": 8,
            "hidden_dim": 32, "vocab_size": 300, "norm_eps": 1e-5, "rope_theta": 1000000,
            "sliding_window": 64, "tied_embeddings": true,
            "ada_rms_norm_t_cond": false, "ada_rms_norm_t_cond_dim": 4
          },
          "audio_encoding_args": {
            "sampling_rate": 16000, "frame_rate": 12.5, "num_mel_bins": 128,
            "hop_length": 160, "window_size": 400, "global_log_mel_max": 1.5
          },
          "transcription_delay_ms": 80, "bos_token_id": 1, "eos_token_id": 2,
          "streaming_pad_token_id": 32, "streaming_word_token_id": 33, "n_left_pad_tokens": 32
        }
        """
        try configJSON.write(
            to: fixtureDir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)

        // All 256 byte tokens plus a few merged tokens (" alpha", " new", " york", " beta").
        var entries: [Data] = (0..<256).map { Data([UInt8($0)]) }
        entries.append(contentsOf: [" al", " alpha", " new", " york", " be", " beta"].map { Data($0.utf8) })
        let vocabJSON = entries
            .map { #"{"token_bytes":"\#($0.base64EncodedString())"}"# }
            .joined(separator: ",")
        let tekkenJSON = """
        {
          "vocab": [\(vocabJSON)],
          "config":{"default_num_special_tokens":38,"default_vocab_size":300},
          "special_tokens":[]
        }
        """
        try tekkenJSON.write(
            to: fixtureDir.appendingPathComponent("tekken.json"), atomically: true, encoding: .utf8)

        try withRandomState(MLXRandom.RandomState(seed: 23)) {
            let weights: [String: MLXArray] = [
                "encoder.conv_layers_0_conv.conv.weight": MLXRandom.normal([16, 3, 128]) * 0.2,
                "encoder.conv_layers_0_conv.conv.bias": MLXRandom.normal([16]) * 0.1,
                "encoder.conv_layers_1_conv.conv.weight": MLXRandom.normal([16, 3, 16]) * 0.2,
                "encoder.conv_layers_1_conv.conv.bias": MLXRandom.normal([16]) * 0.1,
                "encoder.transformer_norm.weight": MLXArray.ones([16], type: Float.self),
                "encoder.audio_language_projection_0.weight": MLXRandom.normal([16, 64]) * 0.2,
                "encoder.audio_language_projection_2.weight": MLXRandom.normal([16, 16]) * 0.2,
                "decoder.tok_embeddings.weight": MLXRandom.normal([300, 16]) * 0.5,
                "decoder.norm.weight": MLXArray.ones([16], type: Float.self),
            ]
            try MLX.save(arrays: weights, url: fixtureDir.appendingPathComponent("model.safetensors"))
        }
        return fixtureDir
    }
}
