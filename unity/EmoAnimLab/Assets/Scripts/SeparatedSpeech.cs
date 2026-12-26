using System;
using System.IO;
using UnityEngine;

namespace EmoAnimLab
{
    // The audio control supplies the trajectory. A separate activity network
    // controls pose updates. Only the recording-wide amplitude sees emotion.
    internal sealed class SeparatedSpeech
    {
        private const uint Magic = 0x31504553; // SEP1
        private readonly DirectSpeech.Layer[] layers = new DirectSpeech.Layer[7];
        private readonly float[] inputMean, inputStd, emotionWeights;
        private readonly float threshold, activeAlpha, baseGain;
        private static readonly float[] NoModulation = new float[DirectSpeech.CodeSize];

        internal SeparatedSpeech(TextAsset asset)
        {
            if (asset == null)
                throw new InvalidDataException("Missing separated speech weights.");
            using var reader = new BinaryReader(new MemoryStream(asset.bytes));
            if (reader.ReadUInt32() != Magic || reader.ReadInt32() != layers.Length)
                throw new InvalidDataException("Expected a seven-layer SEP1 model.");
            inputMean = DirectSpeech.ReadValues(reader, SpeechFeatures.Count);
            inputStd = DirectSpeech.ReadValues(reader, SpeechFeatures.Count, true);
            int inputs = SpeechFeatures.Count;
            for (int i = 0; i < layers.Length; i++)
            {
                layers[i] = new DirectSpeech.Layer(reader, inputs);
                inputs = layers[i].Channels;
                if (inputs != (i == layers.Length - 1 ? 2 : 64))
                    throw new InvalidDataException("Invalid activity layer width.");
            }
            emotionWeights = DirectSpeech.ReadValues(reader, DirectSpeech.CodeSize);
            var config = DirectSpeech.ReadValues(reader, 3);
            threshold = config[0];
            activeAlpha = config[1];
            baseGain = config[2];
            if (activeAlpha <= 0 || activeAlpha > 1 || baseGain <= 0 ||
                reader.BaseStream.Position != reader.BaseStream.Length)
                throw new InvalidDataException("Invalid SEP1 settings or model size.");
        }

        internal float[] Activity(float[,] features)
        {
            var scores = DirectSpeech.Normalize(features, inputMean, inputStd);
            int steps = features.GetLength(0);
            for (int i = 0; i < layers.Length; i++)
                scores = layers[i].Apply(scores, steps, i < layers.Length - 1, null, null);
            // The second channel is an auxiliary speed prediction used in training.
            var alpha = new float[steps];
            for (int t = 0; t < steps; t++)
            {
                float evidence = DirectSpeech.Smooth(scores, 0, steps, t);
                if (!float.IsFinite(evidence))
                    throw new InvalidDataException("Nonfinite activity evidence.");
                float gate = 1f / (1f + Mathf.Exp(-6f * (evidence - threshold)));
                alpha[t] = activeAlpha * (.01f + .99f * gate);
            }
            return alpha;
        }

        private float Gain(float[] code)
        {
            if (code == null || code.Length != emotionWeights.Length)
                throw new ArgumentException("Expected a 64-dimensional emotion vector.");
            float value = 0;
            for (int i = 0; i < code.Length; i++)
                value += emotionWeights[i] * code[i];
            if (!float.IsFinite(value))
                throw new ArgumentException("Nonfinite emotion input.");
            return baseGain * Mathf.Exp(Mathf.Clamp(value, -.35f, .35f));
        }

        internal Quaternion[] Predict(DirectSpeech control, float[,] features, float[] code)
        {
            if (control == null)
                throw new ArgumentNullException(nameof(control));
            float gain = Gain(code);
            var poses = control.Predict6D(features, NoModulation);
            return FilterAndProject(poses, Activity(features), gain);
        }

        internal static Quaternion[] FilterAndProject(float[,] poses, float[] alpha, float gain)
        {
            int steps = alpha.Length;
            var left = new float[steps];
            for (int c = 0; c < poses.GetLength(1); c++)
            {
                // alpha[t] refers to the transition from t-1 to t in both passes.
                left[0] = poses[0, c];
                for (int t = 1; t < steps; t++)
                    left[t] = left[t - 1] + alpha[t] * (poses[t, c] - left[t - 1]);
                float right = poses[steps - 1, c];
                double total = 0;
                for (int t = steps - 1; t >= 0; t--)
                {
                    if (t < steps - 1)
                        right += alpha[t + 1] * (poses[t, c] - right);
                    poses[t, c] = .5f * (left[t] + right);
                    total += poses[t, c];
                }
                float center = (float)(total / steps);
                for (int t = 0; t < steps; t++)
                    poses[t, c] = center + gain * (poses[t, c] - center);
            }
            return DirectSpeech.ProjectTrack(poses);
        }

        internal Quaternion[] Generate(DirectSpeech control, float[,] features, int frames, float[] code)
        {
            if (frames < 1)
                throw new ArgumentOutOfRangeException(nameof(frames));
            var rotations = Predict(control, features, code);
            return control.Playback(features, frames, rotations);
        }
    }
}
