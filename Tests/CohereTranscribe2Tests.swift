import Foundation
import Hub
import MLX
import MLXAudioCore
import MLXNN
import Testing
import Tokenizers

@testable import MLXAudioSTT

private let tinyCohere2ConfigJSON = #"""
    {"model_type":"cohere_asr_v2","vocab_size":32,"tie_word_embeddings":true,"eos_token_id":3,
     "decoder_start_token_id":5,
     "encoder_config":{"hidden_size":16,"num_hidden_layers":2,"num_attention_heads":2,"intermediate_size":32,
       "attention_bias":false,"mlp_bias":true,"rms_norm_eps":1e-6,
       "rope_parameters":{"rope_type":"default","rope_theta":10000.0},"convolution_bias":true,
       "conv_kernel_size":3,"subsampling_factor":8,"subsampling_conv_channels":4,
       "subsampling_conv_kernel_size":3,"subsampling_conv_stride":2,"num_mel_bins":16},
     "decoder_config":{"vocab_size":32,"hidden_size":8,"num_hidden_layers":2,"num_attention_heads":2,
       "num_key_value_heads":1,"head_dim":4,"intermediate_size":16,"attention_bias":false,"mlp_bias":false,
       "rms_norm_eps":1e-6,"rope_parameters":{"rope_type":"default","rope_theta":10000.0},
       "max_position_embeddings":64,"encoder_hidden_size":16},
     "quantization":{"group_size":64,"bits":8,"mode":"affine"}}
    """#

private let cohere2TestTokenizer = Data(#"""
    {"model":{"type":"BPE","vocab":{"<unk>":0,"<0xE9>":1,"<0xA3>":2,"<0x9E>":3,"好":4},
              "unk_token":"<unk>","byte_fallback":true,"merges":[]},
     "added_tokens":[{"id":0,"content":"<unk>","special":true}],
     "decoder":{"type":"ByteFallback"}}
    """#.utf8)

private let cohere2PromptTestTokenizer = Data(#"""
    {"model":{"type":"BPE",
              "vocab":{
                "<unk>":0,"<|pnc|>":1,"<pad>":2,"<|endoftext|>":3,"<|startoftranscript|>":4,
                "▁":5,"<|verbatim|>":6,"<|startofcontext|>":7,"<|unklang|>":8,"<|en|>":9,
                "<|clean|>":10,"l":11,",":12,"▁,":13,"a":14,"b":15,"c":16,"f":17,"é":18,
                "g":19,"p":20,"t":21,"-":22,"4":23,"5":24,"!":25,"?":26,
                "▁a":27,"▁b":28,"▁c":29,"▁g":30,"▁gp":31
              },
              "unk_token":"<unk>","byte_fallback":false,
              "merges":[
                "▁ ,","▁ a","▁ b","▁ c","▁ g","▁g p"
              ]},
     "normalizer":{"type":"Sequence","normalizers":[
       {"type":"Prepend","prepend":"▁"},
       {"type":"Replace","pattern":{"String":" "},"content":"▁"}
     ]},
     "added_tokens":[
       {"id":0,"content":"<unk>","special":true},
       {"id":1,"content":"<|pnc|>","special":true},
       {"id":2,"content":"<pad>","special":true},
       {"id":3,"content":"<|endoftext|>","special":true},
       {"id":4,"content":"<|startoftranscript|>","special":true},
       {"id":6,"content":"<|verbatim|>","special":true},
       {"id":7,"content":"<|startofcontext|>","special":true},
       {"id":8,"content":"<|unklang|>","special":true},
       {"id":9,"content":"<|en|>","special":true},
       {"id":10,"content":"<|clean|>","special":true}
     ],
     "decoder":{"type":"Sequence","decoders":[
       {"type":"Replace","pattern":{"String":"▁"},"content":" "},
       {"type":"Fuse"},
       {"type":"Strip","content":" ","start":1,"stop":0}
     ]}}
    """#.utf8)

private func makeCohere2PromptTestModel() throws -> CohereTranscribe2Model {
    let model = CohereTranscribe2Model(try tinyCohere2Config())
    let json = try #require(JSONSerialization.jsonObject(with: cohere2PromptTestTokenizer) as? [NSString: Any])
    model.tokenizer = try AutoTokenizer.from(
        tokenizerConfig: ["tokenizer_class": "TokenizersBackend", "unk_token": "<unk>"],
        tokenizerData: Config(json))
    return model
}

private func tinyCohere2Config() throws -> CohereTranscribe2Config {
    try JSONDecoder().decode(CohereTranscribe2Config.self, from: Data(tinyCohere2ConfigJSON.utf8))
}

struct CohereTranscribe2Tests {
    // With TF32 disabled, the CI GPU's maximum differences from the Python
    // GPU fixtures were 0.000121 and 0.000167. CPU uses its own reference.
    private func frontendTolerance(on device: Device) -> Float {
        device == .cpu ? 1e-5 : 2e-4
    }

    private func precisionReference() throws -> [String: MLXArray] {
        // Generated with Python MLX 0.32.4 and MLX_ENABLE_TF32=0, as in CI.
        let url = try #require(Bundle.module.url(
            forResource: "cohere2_precision", withExtension: "safetensors", subdirectory: "media"))
        return try MLX.loadArrays(url: url)
    }

    @Test(arguments: [Device.gpu, .cpu])
    func ditherMatchesPythonPreciseInverseErf(device: Device) throws {
        try Device.withDefaultDevice(device) {
            let reference = try precisionReference()
            let expected = try #require(reference["noise"])
            let actual = CohereTranscribe2AudioMath.normal(count: expected.size)
            let error = MLX.abs(actual - expected).max().item(Float.self)
            // Frozen references allow last-bit float32 rounding across CPU/GPU kernels.
            #expect(error < 1e-6)
        }
    }

    @Test(arguments: [Device.gpu, .cpu])
    func frontendMatchesPythonThroughNormalization(device: Device) throws {
        try Device.withDefaultDevice(device) {
            let reference = try precisionReference()
            let (actual, valid) = CohereTranscribe2Audio.features(
                try #require(reference["audio"]), filters: CohereTranscribe2Audio.melFilterbank(numMels: 128))
            #expect(valid == 100)
            // Compare each backend to Python on that backend; CPU FFT/reduction kernels
            // differ from Metal even with TF32 disabled.
            let expected = try #require(reference[device == .cpu ? "features_cpu" : "features"])
            #expect(actual.shape == expected.shape)
            let error = MLX.abs(actual - expected).max().item(Float.self)
            #expect(error < frontendTolerance(on: device))
        }
    }

    @Test func decoderPrefillProjectionMatchesPython() throws {
        let reference = try precisionReference()
        let weight = try #require(reference["projection_weight"])
        let hidden = try #require(reference["projection_hidden"])
        let expected = try #require(reference["projection_logits"])
        // Compare Python's full-prompt projection in the same float32 test mode.
        let fullProjection = matmul(hidden, weight.T)[0..., -1, 0...]
        let referenceError = MLX.abs(fullProjection - expected).max().item(Float.self)
        #expect(referenceError < 1e-6)
        for tied in [true, false] {
            var config = try tinyCohere2Config()
            config.tieWordEmbeddings = tied
            let model = CohereTranscribe2Model(config)
            if tied {
                try model.model.decoder.embedTokens.update(parameters: ModuleParameters.unflattened([("weight", weight)]), verify: .all)
            } else {
                try #require(model.projOut).update(parameters: ModuleParameters.unflattened([("weight", weight)]), verify: .all)
            }
            #expect(MLX.all(model.decoderLogits(hidden) .== fullProjection).item(Bool.self))
        }
    }

    @Test func configDecoding() throws {
        let config = try tinyCohere2Config()
        #expect(config.modelType == "cohere_asr_v2")
        #expect(config.decoderStartTokenId == 5)
        #expect(config.encoder.headDim == 8)
        #expect(config.encoder.ropeTheta == 10000)
        #expect(config.decoder.numKeyValueHeads == 1)
        #expect(config.decoder.encoderHiddenSize == 16)
        #expect(config.perLayerQuantization?.quantization?.bits == 8)
    }

    @Test func modelTypeFromRepository() {
        #expect(STT.inferModelType(from: "mlx-community/cohere-transcribe-2.0-8bit") == "cohere_asr_v2")
        #expect(STT.inferModelType(from: "mlx-community/cohere-transcribe-2.0-nano-8bit") == "cohere_asr_v2")
        #expect(STT.inferModelType(from: "beshkenadze/cohere-transcribe-03-2026-mlx-fp16") == "cohere_asr")
    }

    @Test func featuresNormalizeTheCompleteFramesAndZeroTheRest() {
        let audio = MLXRandom.normal([16_050], key: MLXRandom.key(7)) * 0.1
        let filters = CohereTranscribe2Audio.melFilterbank(numMels: 16)
        let (features, valid) = CohereTranscribe2Audio.features(audio, filters: filters)
        // A centered STFT has one more frame than complete hops.
        #expect(features.shape == [1, 101, 16])
        #expect(valid == 100)
        let head = features[0, ..<valid]
        #expect(MLX.abs(head.mean(axis: 0)).max().item(Float.self) < 1e-4)
        let std = MLX.sqrt(head.variance(axis: 0, ddof: 1))
        #expect(MLX.abs(std - 1).max().item(Float.self) < 1e-3)
        #expect(MLX.abs(features[0, valid...]).max().item(Float.self) == 0)
    }

    @Test(arguments: [Device.cpu, Device.gpu])
    func frontendMatchesPythonReference(device: Device) throws {
        // Synthetic audio and features from mlx-audio 972abd5 / MLX 0.32.4.
        // Covers the window, mel-filter precision and reduction layout that affect CTC boundaries.
        let url = try #require(Bundle.module.url(forResource: "cohere2_frontend", withExtension: "safetensors", subdirectory: "media"))
        try Device.withDefaultDevice(device) {
            let reference = try MLX.loadArrays(url: url)
            let (features, valid) = CohereTranscribe2Audio.features(
                try #require(reference["audio"]), filters: CohereTranscribe2Audio.melFilterbank(numMels: 128))
            // Compare each backend to Python on that backend; CPU FFT/reduction kernels
            // differ from Metal even with TF32 disabled.
            let expected = try #require(reference[device == .cpu ? "features_cpu" : "features"])
            #expect(valid == 5)
            #expect(features.shape == expected.shape)
            // A float32 ULP at a BF16 midpoint can change its rounded BF16 value;
            // cross-device fixtures therefore compare the float32 features directly.
            let error = MLX.abs(features - expected).max().item(Float.self)
            #expect(error < frontendTolerance(on: device))
        }
    }

    @Test func waveformHandlesBothChannelLayoutsAndSourceRate() throws {
        let frames = MLXArray(0..<8000).asType(.float32) / 8000
        let stereo = MLX.stacked([frames, -frames], axis: 0)
        for input in [stereo, stereo.T] {
            let mono = try CohereTranscribe2Audio.prepareWaveform(input, inputSampleRate: 8000)
            #expect(mono.shape == [16000])
            #expect(mono.abs().max().item(Float.self) == 0)
        }
        // mlx_audio.resample.resample_audio_array, including edge padding and a fractional last frame.
        let resampled = try CohereTranscribe2Audio.prepareWaveform(MLXArray([Float(1), 0, -1, 0, 0.5]), inputSampleRate: 24000)
        let expected = MLXArray([Float(0.95461148), -0.59969914, -0.18939112, 0.63895369])
        #expect(resampled.shape == expected.shape)
        #expect(MLX.abs(resampled - expected).max().item(Float.self) < 1e-7)
        #expect(throws: STTError.self) {
            try CohereTranscribe2Audio.prepareWaveform(frames, inputSampleRate: 0)
        }
    }

    @Test func subsamplerLengthsUseFloorDivision() throws {
        let config = try tinyCohere2Config()
        let subsampler = CohereTranscribe2Subsampler(config.encoder)
        // 101 frames, 100 valid: 100 → 50 → 25 → 13, while the output has 13 frames.
        let (out, lengths) = subsampler(MLXArray.ones([1, 101, 16]), lengths: MLXArray([Int32(100)]))
        #expect(out.shape == [1, 13, 16])
        #expect(lengths.asArray(Int32.self) == [13])
        // 96 valid: 96 → 48 → 24 → 12, where exact division would keep a 13th frame.
        #expect(subsampler(MLXArray.ones([1, 101, 16]), lengths: MLXArray([Int32(96)])).1.asArray(Int32.self) == [12])
    }

    @Test func decoderCacheMatchesAFullPass() throws {
        let config = try tinyCohere2Config()
        let model = CohereTranscribe2Model(config)
        model.train(false)
        let features = MLXRandom.normal([1, 81, 16], key: MLXRandom.key(1))
        let (encoded, valid) = model.model.encoder(features, lengths: MLXArray([Int32(80)]))
        #expect(encoded.shape == [1, 11, 16])
        let memory = model.model.decoder.proj(encoded)
        let mask = valid[0..., .newAxis, .newAxis, 0...]
        let ids: [Int32] = [5, 7, 9, 11, 13]
        let layers = model.model.decoder.layers

        let full = model.model.decoder(
            MLXArray(ids).reshaped(1, -1), memory: memory, memoryMask: mask,
            cache: layers.map { _ in KVCacheSimple() }, crossCache: layers.map { _ in CohereTranscribe2CrossCache() })

        let cache: [KVCache] = layers.map { _ in KVCacheSimple() }
        let crossCache = layers.map { _ in CohereTranscribe2CrossCache() }
        var stepped = model.model.decoder(
            MLXArray(Array(ids[..<3])).reshaped(1, -1), memory: memory, memoryMask: mask,
            cache: cache, crossCache: crossCache)
        for id in ids[3...] {
            stepped = model.model.decoder(
                MLXArray([id]).reshaped(1, 1), memory: memory, memoryMask: mask, cache: cache, crossCache: crossCache)
        }
        // The cached steps see the same history as one pass, up to the attention kernels' rounding...
        #expect(MLX.abs(full[0, -1] - stepped[0, -1]).max().item(Float.self) < 1e-2)
        // ...and far from a step that has none.
        let alone = model.model.decoder(
            MLXArray([ids[4]]).reshaped(1, 1), memory: memory, memoryMask: mask,
            cache: layers.map { _ in KVCacheSimple() }, crossCache: layers.map { _ in CohereTranscribe2CrossCache() })
        #expect(MLX.abs(full[0, -1] - alone[0, -1]).max().item(Float.self) > 0.1)
        #expect(model.model.decoder.embedTokens.asLinear(full).shape == [1, 5, 32])
    }

    @Test func longAudioIsCutAtTheQuietestPointBefore35Seconds() {
        var samples = [Float](repeating: 0.5, count: 50 * 16000)
        let quiet = 32 * 16000
        for i in quiet ..< quiet + 1600 { samples[i] = 0 }
        let waveform = MLXArray(samples)
        #expect(CohereTranscribe2Model.chunkEnd(waveform, from: 0) == quiet)
        #expect(CohereTranscribe2Model.chunkEnd(waveform, from: quiet) == 50 * 16000)
    }

    @Test func chineseAndJapaneseJoinWithoutSpaces() {
        for language in ["zh", "ja", "en", "auto"] {
            var joiner = CohereTranscribe2Model.ChunkJoiner(language: language)
            #expect(joiner.knownSeparator == "")
            #expect(joiner.append("你好", isLast: false) == "你好")
            #expect(joiner.knownSeparator == (language == "auto" ? nil : language == "en" ? " " : ""))
            let second = joiner.append("世界", isLast: false)
            let third = joiner.append("university", isLast: true)
            if language == "auto" {
                #expect(second.isEmpty)
                #expect(third == " 世界 university")
            } else {
                #expect(second == (language == "en" ? " 世界" : "世界"))
                #expect(third == (language == "en" ? " university" : "university"))
            }
        }
    }

    @Test func cancelledGenerationThrowsAndProtocolReturnsEmpty() async throws {
        try await Task {
            let model = CohereTranscribe2Model(try tinyCohere2Config())
            let audio = MLXArray.zeros([16000])
            withUnsafeCurrentTask { $0?.cancel() }
            #expect(throws: CancellationError.self) {
                try model.generate(audio: audio, options: .init())
            }
            let output = model.generate(audio: audio, generationParameters: model.defaultGenerationParameters)
            #expect(output.segments?.isEmpty == true)
            #expect(output.generationTokens == 0)
        }.value
    }

    @Test func sanitizePreservesFloat32AlignmentHeadsAndMapsOriginalConvolutions() {
        let weights: [String: MLXArray] = [
            "model.decoder.norm.weight": .ones([8]),
            "aux_ctc.boundary_head.out.weight": .ones([2, 4, 1], dtype: .bfloat16),
            "aux_ctc.heads.8.net.1.weight": .ones([4, 4, 1], dtype: .bfloat16),
            "encoder.pre_encode.conv.0.weight": .ones([4, 1, 3, 3]),
            "preprocessor.featurizer.window": .ones([400]),
            "proj_out.weight": .ones([32, 8]),
        ]
        let output = CohereTranscribe2Model.sanitize(weights, tieWordEmbeddings: true, expectedShapes: [
            "word_boundary_head.classifier.weight": [2, 1, 4],
            "word_timestamp_head.8.weight": [4, 1, 4],
            "model.encoder.subsampler.layers.0.weight": [4, 3, 3, 1],
        ])
        #expect(output.count == 4)
        #expect(output["word_boundary_head.classifier.weight"]?.shape == [2, 1, 4])
        #expect(output["word_timestamp_head.8.weight"]?.dtype == .float32)
        #expect(output["model.encoder.subsampler.layers.0.weight"]?.shape == [4, 3, 3, 1])
    }

    @Test func alignmentConfigurationAndHeadShapes() throws {
        var config = try tinyCohere2Config()
        config.alignment = try JSONDecoder().decode(CohereTranscribe2AlignmentConfig.self, from: Data(#"{"word_timestamp_layer":0,"word_boundary_layer":1,"vocab_size":20,"hidden_size":8}"#.utf8))
        let model = CohereTranscribe2Model(config)
        let shapes = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.shape) })
        #expect(shapes["word_timestamp_head.0.weight"] == [20, 1, 16])
        #expect(shapes["word_boundary_head.subframe_embeddings"] == [8, 8])
        let features = MLXRandom.normal([1, 81, 16], key: MLXRandom.key(3))
        let (_, _, states) = model.model.encoder.encode(features, lengths: MLXArray([Int32(80)]), capture: [0, 1])
        let head = try #require(model.wordBoundaryHead)
        let boundary = head(try #require(states[1]), features: features[0..., ..<80, 0...])
        #expect(boundary.shape == [1, 80, 2])
        #expect(MLX.isNaN(boundary).any().item(Bool.self) == false)
    }

    @Test func alignmentNormalizationMatchesReference() {
        #expect(CohereTranscribe2WordAligner.normalizeText("Straße İΣς K ﬃ １２.３!") == "strasse i̇σσ k ffi 12.3")
        #expect(CohereTranscribe2WordAligner.normalizeText("你好 世界。", language: "zh") == "你好世界")
        #expect(CohereTranscribe2WordAligner.normalizeText("一.二 ¹.²") == "一二 1.2")
        #expect(CohereTranscribe2WordAligner.normalizePiece("▁HELLO!") == "▁hello")
        #expect(CohereTranscribe2WordAligner.normalizePiece("<0xE2>") == "<0xE2>")
        #expect(CohereTranscribe2WordAligner.normalizePiece("▁!?") == "")
    }

    @Test func partialAlignmentCheckpointLoadsModelShardsOnly() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        var json = try #require(JSONSerialization.jsonObject(with: Data(tinyCohere2ConfigJSON.utf8)) as? [String: Any])
        json["alignment_head_config"] = ["word_timestamp_layer": 0]
        json["word_timestamp_vocab_size"] = 12
        var encoder = try #require(json["encoder_config"] as? [String: Any])
        encoder["head_dim"] = 4
        json["encoder_config"] = encoder
        let configData = try JSONSerialization.data(withJSONObject: json)
        try configData.write(to: directory.appendingPathComponent("config.json"))
        let config = try JSONDecoder().decode(CohereTranscribe2Config.self, from: configData)
        let parameters = CohereTranscribe2Model(config).parameters().flattened()
        #expect(config.encoder.headDim == 4)
        #expect(parameters.contains { $0.0 == "word_timestamp_head.0.weight" && $0.1.shape == [12, 1, 16] })
        let split = parameters.count / 2
        try MLX.save(arrays: Dictionary(uniqueKeysWithValues: parameters.prefix(split)),
                     url: directory.appendingPathComponent("model-00001-of-00002.safetensors"))
        try MLX.save(arrays: Dictionary(uniqueKeysWithValues: parameters.dropFirst(split)),
                     url: directory.appendingPathComponent("model-00002-of-00002.safetensors"))
        try MLX.save(arrays: ["other": MLXArray(1)], url: directory.appendingPathComponent("extras.safetensors"))
        try cohere2TestTokenizer.write(to: directory.appendingPathComponent("tokenizer.json"))
        try Data(#"{"tokenizer_class":"TokenizersBackend","unk_token":"<unk>"}"#.utf8)
            .write(to: directory.appendingPathComponent("tokenizer_config.json"))
        let model = try await CohereTranscribe2Model.fromModelDirectory(directory)
        #expect(!model.supportsWordTimestamps)
        let audio = MLXArray.zeros([100])
        let empty = try model.generate(audio: audio, options: .init())
        #expect(empty.segments?.isEmpty == true)
        #expect(empty.promptTokens == 0 && empty.generationTokens == 0)
        #expect(throws: STTError.self) {
            try model.generate(audio: audio, options: .init(wordTimestamps: true))
        }
    }

    @Test func cjkAlignmentPreservesEachByteFallbackCharacter() throws {
        let json = try #require(JSONSerialization.jsonObject(with: cohere2TestTokenizer) as? [NSString: Any])
        let tokenizer = try AutoTokenizer.from(
            tokenizerConfig: ["tokenizer_class": "TokenizersBackend", "unk_token": "<unk>"],
            tokenizerData: Config(json))
        let aligner = try CohereTranscribe2WordAligner(tokenizer: tokenizer, tokenizerJSON: cohere2TestTokenizer)
        for language in ["zh", "ja"] {
            let words = try aligner.align(
                text: "飞飞好", language: language, logits: .zeros([16, aligner.vocabulary.count + 1]),
                boundaries: .zeros([128, 2]), length: 128, offset: 0, subsamplingFactor: 8)
            #expect(words.compactMap { $0["word"] as? String } == ["飞", "飞", "好"])
        }
    }

    @Test func ctcRepeatedLabelsAndTiesMatchReference() throws {
        let zeros = [Float](repeating: 0, count: 16)
        let repeated = try CohereTranscribe2WordAligner.ctcSpans(logits: zeros, classes: 4, labels: [1, 1], blank: 3)
        #expect(repeated.map { [$0.0, $0.1] } == [[0, 1], [2, 3]])
        let distinct = try CohereTranscribe2WordAligner.ctcSpans(logits: zeros, classes: 4, labels: [1, 2], blank: 3)
        #expect(distinct.map { [$0.0, $0.1] } == [[0, 1], [1, 2]])
        #expect(throws: (any Error).self) {
            try CohereTranscribe2WordAligner.ctcSpans(logits: Array(zeros.prefix(8)), classes: 4, labels: [1, 1], blank: 3)
        }
    }

    @Test func boundaryRefinementMatchesReferenceAndRejectsImpossibleDurations() throws {
        var starts = [Double](repeating: -10, count: 32), ends = starts
        starts[3] = 0; starts[17] = 0; ends[12] = 0; ends[26] = 0
        let result = try CohereTranscribe2WordAligner.placeBoundaries(
            startScores: starts, endScores: ends, anchors: [(0, 8), (16, 24)])
        #expect(result.map { [$0.0, $0.1] } == [[3, 12], [17, 26]])
        #expect(throws: (any Error).self) {
            try CohereTranscribe2WordAligner.placeBoundaries(startScores: [0, 0], endScores: [0, 0], anchors: [(0, 1)])
        }
    }

    @Test func promptTokensPreserveEmptyContextParityAndSpliceRawContext() throws {
        let model = try makeCohere2PromptTestModel()
        let baseline = try model.promptTokens(language: "en", transcriptMode: "clean")
        #expect(baseline == [5, 7, 4, 1, 10, 9])
        #expect(try model.promptTokens(language: "en", transcriptMode: "clean", context: nil, contextTerms: []) == baseline)
        #expect(try model.promptTokens(language: "en", transcriptMode: "clean", context: "", contextTerms: []) == baseline)
        #expect(try model.promptTokens(language: "en", transcriptMode: "clean", context: "   \n ", contextTerms: []) == baseline)
        #expect(try model.promptTokens(language: "en", transcriptMode: "clean", contextTerms: ["", "  "]) == baseline)

        let rawContext = "ab, gpt-4"
        let expectedContextIds = try #require(model.tokenizer).encode(text: rawContext, addSpecialTokens: false)
        #expect(expectedContextIds == [27, 15, 12, 31, 21, 22, 23])
        let withContext = try model.promptTokens(language: "en", transcriptMode: "clean", context: rawContext)
        #expect(withContext == [5, 7] + expectedContextIds + [4, 1, 10, 9])

        let capped = try model.promptTokens(
            language: "en", transcriptMode: "clean", context: rawContext, maxContextTokens: 2)
        #expect(capped == [5, 7, 27, 15, 4, 1, 10, 9])
    }

    @Test func encodeContextTermsDeduplicatesPacksAndStopsWithoutSplitting() throws {
        let model = try makeCohere2PromptTestModel()
        let tokenizer = try #require(model.tokenizer)

        // Deduplicates trimmed terms by lowercased letters/digits (preserving digits like 4 vs 5,
        // Unicode letters like café, and falling back to lowercased string for punctuation-only terms).
        let terms = [
            "  ab  ", "", "   ", "AB", "a-b",
            "gpt-4", "gpt 4", "gpt-5",
            "café", "CAFÉ",
            "!!", "!!", "??",
        ]
        let expectedPieces = ["ab", ", gpt-4", ", gpt-5", ", café", ", !!", ", ??"]
        let pieceIds = expectedPieces.map { tokenizer.encode(text: $0, addSpecialTokens: false) }
        #expect(pieceIds[0] == [27, 15])
        #expect(pieceIds[1] == [13, 31, 21, 22, 23])

        let full = try model.encodeContextTerms(terms, maxTokens: 256)
        #expect(full == pieceIds.flatMap { $0 })

        // Verify promptTokens splices packed terms between <|startofcontext|> and <|startoftranscript|>.
        let prompt = try model.promptTokens(language: "en", transcriptMode: "verbatim", contextTerms: terms)
        #expect(prompt == [5, 7] + full + [4, 1, 6, 9])

        // Cap mid-way into entry 1 (", gpt-4"): must stop before exceeding maxTokens without splitting entry 1.
        let firstCount = pieceIds[0].count
        let secondCount = pieceIds[1].count
        let cappedBeforeSecond = try model.encodeContextTerms(terms, maxTokens: firstCount + secondCount - 1)
        #expect(cappedBeforeSecond == pieceIds[0])

        let cappedExactSecond = try model.encodeContextTerms(terms, maxTokens: firstCount + secondCount)
        #expect(cappedExactSecond == pieceIds[0] + pieceIds[1])

        // First term itself larger than maxTokens -> returns empty without splitting.
        let tooSmall = try model.encodeContextTerms(["gpt-4", "ab"], maxTokens: 3)
        #expect(tooSmall.isEmpty)
        #expect(try model.encodeContextTerms(terms, maxTokens: 0).isEmpty)
    }

    @Test func promptTokensRejectsInvalidContextCombinations() throws {
        let model = try makeCohere2PromptTestModel()
        #expect(throws: STTError.self) {
            try model.promptTokens(language: "en", context: "ab", contextTerms: ["gpt-4"])
        }
        #expect(throws: STTError.self) {
            try model.promptTokens(language: "en", context: "ab", contextTerms: ["  "])
        }
        #expect(throws: STTError.self) {
            try model.promptTokens(language: "en", maxContextTokens: -1)
        }
        #expect(throws: STTError.self) {
            try model.encodeContextTerms(["ab"], maxTokens: -1)
        }
    }

    @Test func transcribeWithContextEnforcesBudgetAndTracksPromptTokens() throws {
        let model = try makeCohere2PromptTestModel()
        model.train(false)
        // Tiny audio (>= 160 samples = 1 hop) so transcribe runs the decoder path.
        let audio = MLXArray.zeros([1600])
        let params = STTGenerateParameters(maxTokens: 2, temperature: 0, language: "en")

        // Preserves existing 3-argument CohereTranscribe2Options initializer compatibility.
        let baselineOptions = CohereTranscribe2Options(transcriptMode: .clean, wordTimestamps: false, inputSampleRate: 16_000)
        let baselineOutput = try model.generate(audio: audio, generationParameters: params, options: baselineOptions)
        #expect(baselineOutput.promptTokens == 6)

        let terms = ["ab", "gpt-4", "café"]
        let expectedPrompt = try model.promptTokens(language: "en", transcriptMode: "clean", contextTerms: terms)
        #expect(expectedPrompt.count > 6)

        let contextOptions = CohereTranscribe2Options(
            transcriptMode: .clean, wordTimestamps: false, inputSampleRate: 16_000, contextTerms: terms)
        let contextOutput = try model.generate(audio: audio, generationParameters: params, options: contextOptions)
        #expect(contextOutput.promptTokens == expectedPrompt.count)
        #expect(contextOutput.totalTokens == contextOutput.promptTokens + contextOutput.generationTokens)

        let rawOptions = CohereTranscribe2Options(transcriptMode: .clean, context: "ab, gpt-4")
        let expectedRawPrompt = try model.promptTokens(language: "en", transcriptMode: "clean", context: "ab, gpt-4")
        let rawOutput = try model.generate(audio: audio, generationParameters: params, options: rawOptions)
        #expect(rawOutput.promptTokens == expectedRawPrompt.count)

        // Oversized prompt (>= maxPositionEmbeddings == 64) must fail with STTError.invalidInput.
        let oversizedContext = Array(repeating: "ab", count: 35).joined(separator: " ")
        let oversizedOptions = CohereTranscribe2Options(transcriptMode: .clean, context: oversizedContext)
        #expect(throws: STTError.self) {
            try model.generate(audio: audio, generationParameters: params, options: oversizedOptions)
        }
    }
}

/// Opt-in: set COHERE_TRANSCRIBE2_MODEL_DIR to a downloaded MLX checkpoint, such as
/// mlx-community/cohere-transcribe-2.0-nano-8bit. Never downloads in CI.
struct CohereTranscribe2CheckpointTests {
    @Test(.enabled(if: ProcessInfo.processInfo.environment["COHERE_TRANSCRIBE2_MODEL_DIR"] != nil))
    func transcribesTheTestRecording() async throws {
        let path = try #require(ProcessInfo.processInfo.environment["COHERE_TRANSCRIBE2_MODEL_DIR"])
        let loaded = try await STT.loadModel(modelRepo: path)
        let model = try #require(loaded as? CohereTranscribe2Model)
        #expect(model.supportsWordTimestamps)
        #expect(try model.promptTokens(language: "en") == [13764, 7, 4, 5, 221, 62])
        #expect(try model.promptTokens(language: "auto") == [13764, 7, 4, 5, 221, 21])
        #expect(try model.promptTokens(language: "en", transcriptMode: "clean") != model.promptTokens(language: "en"))

        let url = try #require(Bundle.module.url(forResource: "multi_speaker", withExtension: "wav", subdirectory: "media"))
        let (_, audio) = try loadAudioArray(from: url, sampleRate: model.sampleRate)
        let parameters = STTGenerateParameters(maxTokens: 512, temperature: 0, topP: 1, language: "en")
        let options = CohereTranscribe2Options(wordTimestamps: true)
        let empty = try model.generate(audio: MLXArray.zeros([159]), generationParameters: parameters, options: options)
        #expect(empty.segments?.isEmpty == true && empty.generationTokens == 0)
        let output = try model.generate(audio: audio, generationParameters: parameters, options: options)
        #expect(output.text.contains("This is Diane in New Jersey."))
        #expect(output.text.contains("originally from Chicago"))

        var streamed = ""
        var result: STTOutput?
        for try await event in model.generateStream(audio: audio, generationParameters: parameters, options: options) {
            switch event {
            case .token(let token): streamed += token
            case .result(let output): result = output
            default: break
            }
        }
        #expect(result?.text == output.text)
        #expect(streamed == output.text)
        let words = try #require(output.segments?.first?["words"] as? [[String: Any]])
        #expect(!words.isEmpty)
        let streamedWords = try #require(result?.segments?.first?["words"] as? [[String: Any]])
        #expect(NSDictionary(dictionary: ["words": words]).isEqual(to: ["words": streamedWords]))

        // 90 s: three chunks, cut where the recording repeats.
        let long = try model.generate(audio: MLX.concatenated([audio, audio, audio]), generationParameters: parameters, options: options)
        #expect(long.segments?.count == 3)
        #expect(long.text == [output.text, output.text, output.text].joined(separator: " "))
        for segment in long.segments ?? [] {
            let start = try #require(segment["start"] as? Double)
            let end = try #require(segment["end"] as? Double)
            let words = try #require(segment["words"] as? [[String: Any]])
            var previousEnd = start
            for word in words {
                let wordStart = try #require(word["start"] as? Double)
                let wordEnd = try #require(word["end"] as? Double)
                #expect(wordStart >= previousEnd - 0.001)
                #expect(wordEnd >= wordStart + 0.059)
                #expect(wordEnd <= end + 0.001)
                previousEnd = wordEnd
            }
        }

        await Task {
            var sawToken = false
            #expect(throws: CancellationError.self) {
                try model.transcribe(audio, parameters: parameters, options: options) { _ in
                    sawToken = true
                    withUnsafeCurrentTask { $0?.cancel() }
                }
            }
            #expect(sawToken)
        }.value
    }
}
