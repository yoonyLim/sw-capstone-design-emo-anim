using System;
using System.IO;
using UnityEngine;

namespace EmoAnimLab
{
    // The legacy DSP1 network and the matched DSP2 variants use the same fixed rig.
    internal sealed class DirectSpeech
    {
        private const uint Magic = 0x31505344; // DSP1
        private const uint Conditioned = 0x32505344; // DSP2
        internal const int CodeSize = 64;
        private readonly float[][] modulations;
        private const int RigJoints = 75;
        private const int PredictedJoints = 16;
        private const int Outputs = PredictedJoints * 6;
        private readonly int[] joints = new int[PredictedJoints];
        private readonly Quaternion[] rest = new Quaternion[RigJoints];
        private readonly float[] inputMean, inputStd, outputMean, outputStd;
        private readonly Layer[] layers;

        internal DirectSpeech(TextAsset weights)
        {
            if (weights == null)
                throw new InvalidDataException("Missing direct speech weights.");
            using var reader = new BinaryReader(new MemoryStream(weights.bytes));
            uint format = reader.ReadUInt32();
            if (format != Magic && format != Conditioned)
                throw new InvalidDataException("Unrecognized direct speech model.");
            int count = reader.ReadInt32();
            if (count is < 1 or > 32 || reader.ReadInt32() != PredictedJoints ||
                reader.ReadInt32() != SpeechFeatures.Count)
                throw new InvalidDataException("Unexpected direct speech model dimensions.");
            for (int i = 0; i < joints.Length; i++)
            {
                int joint = reader.ReadInt32();
                if (!(joint is >= 1 and <= 12 or >= 36 and <= 39) || Array.IndexOf(joints, joint, 0, i) >= 0)
                    throw new InvalidDataException("Invalid upper-body joint mapping.");
                joints[i] = joint;
            }
            for (int i = 0; i < rest.Length; i++)
                rest[i] = MotionComparison.ReadRotation(reader);
            inputMean = ReadValues(reader, SpeechFeatures.Count);
            inputStd = ReadValues(reader, SpeechFeatures.Count, true);
            outputMean = ReadValues(reader, Outputs);
            outputStd = ReadValues(reader, Outputs, true);
            layers = new Layer[count];
            int channels = SpeechFeatures.Count;
            for (int i = 0; i < count; i++)
            {
                layers[i] = new Layer(reader, channels);
                channels = layers[i].Channels;
            }
            if (format == Conditioned)
            {
                if (count != 7 || layers[0].Channels != CodeSize || layers[2].Channels != CodeSize)
                    throw new InvalidDataException("Unexpected emotion modulation layers.");
                modulations = new[] { ReadValues(reader, 2 * CodeSize * CodeSize),
                                      ReadValues(reader, 2 * CodeSize * CodeSize) };
            }
            if (channels != Outputs || reader.BaseStream.Position != reader.BaseStream.Length)
                throw new InvalidDataException("Invalid direct speech output or model size.");
        }

        internal static float[] ReadValues(BinaryReader reader, int count, bool positive = false)
        {
            var values = new float[count];
            for (int i = 0; i < count; i++)
            {
                float value = reader.ReadSingle();
                if (!float.IsFinite(value) || (positive && value <= 0))
                    throw new InvalidDataException("Invalid direct speech model parameter.");
                values[i] = value;
            }
            return values;
        }

        internal sealed class Layer
        {
            internal readonly int Channels;
            private readonly int inputs, width, dilation;
            private readonly float[] weights, bias;

            internal Layer(BinaryReader reader, int inputs)
            {
                this.inputs = inputs;
                Channels = reader.ReadInt32();
                width = reader.ReadInt32();
                dilation = reader.ReadInt32();
                if (Channels is < 1 or > 256 || width is < 1 or > 31 || width % 2 == 0 ||
                    dilation is < 1 or > 256)
                    throw new InvalidDataException("Invalid temporal convolution dimensions.");
                weights = ReadValues(reader, Channels * inputs * width);
                bias = ReadValues(reader, Channels);
            }

            // PyTorch Conv1d stores weights in [output, input, tap] order.
            // Time is contiguous, so each tap reads and writes one linear span.
            internal float[] Apply(float[] input, int steps, bool relu, float[] matrix, float[] condition)
            {
                var output = new float[Channels * steps];
                int index = 0;
                for (int channel = 0; channel < Channels; channel++)
                {
                    int destination = channel * steps;
                    Array.Fill(output, bias[channel], destination, steps);
                    for (int source = 0; source < inputs; source++)
                    {
                        for (int tap = 0; tap < width; tap++)
                        {
                            float weight = weights[index++];
                            int shift = (tap - width / 2) * dilation;
                            int start = Math.Max(0, -shift);
                            int stop = steps - Math.Max(0, shift);
                            int offset = source * steps + shift;
                            for (int t = start; t < stop; t++)
                                output[destination + t] += weight * input[offset + t];
                        }
                    }
                }
                // Apply the two condition-dependent terms before the ReLU.
                if (matrix != null)
                {
                    for (int ch = 0; ch < Channels; ch++)
                    {
                        float scale = 0, shift = 0;
                        for (int k = 0; k < CodeSize; k++)
                        {
                            scale += matrix[ch * CodeSize + k] * condition[k];
                            shift += matrix[(ch + Channels) * CodeSize + k] * condition[k];
                        }
                        int end = (ch + 1) * steps;
                        for (int i = ch * steps; i < end; i++)
                            output[i] = output[i] * (1 + scale) + shift;
                    }
                }
                if (relu)
                    for (int i = 0; i < output.Length; i++)
                        output[i] = Math.Max(0, output[i]);
                return output;
            }
        }

        // The timing and activity networks both read channel-major standardized speech.
        internal static float[] Normalize(float[,] features, float[] mean, float[] scale)
        {
            if (features == null || features.GetLength(0) < 1 || features.GetLength(1) != SpeechFeatures.Count)
                throw new ArgumentException("Expected a nonempty speech feature track.");
            int steps = features.GetLength(0);
            var values = new float[steps * SpeechFeatures.Count];
            for (int channel = 0; channel < SpeechFeatures.Count; channel++)
                for (int t = 0; t < steps; t++)
                {
                    float z = (features[t, channel] - mean[channel]) / scale[channel];
                    if (!float.IsFinite(z))
                        throw new ArgumentException("Nonfinite speech features.");
                    values[channel * steps + t] = z;
                }
            return values;
        }

        internal static float Smooth(float[] values, int start, int steps, int t)
        {
            int end = start + steps - 1;
            int i = start + t;
            return (values[Math.Max(start, i - 2)] + 4 * values[Math.Max(start, i - 1)]
                + 6 * values[i] + 4 * values[Math.Min(end, i + 1)] + values[Math.Min(end, i + 2)]) / 16f;
        }

        internal float[,] Predict6D(float[,] features, float[] condition)
        {
            if ((modulations == null) != (condition == null) ||
                (condition != null && (condition.Length != CodeSize || Array.Exists(condition, x => !float.IsFinite(x)))))
                throw new ArgumentException("Expected the speech model's matching condition vector.");
            var values = Normalize(features, inputMean, inputStd);
            int steps = features.GetLength(0);
            for (int i = 0; i < layers.Length; i++)
            {
                var matrix = modulations != null && (i == 0 || i == 2) ? modulations[i / 2] : null;
                values = layers[i].Apply(values, steps, i < layers.Length - 1, matrix, condition);
            }
            for (int channel = 0; channel < Outputs; channel++)
            {
                int offset = channel * steps;
                for (int t = 0; t < steps; t++)
                    values[offset + t] = outputMean[channel] + outputStd[channel] * values[offset + t];
            }

            // Both generators smooth before projection to SO(3).
            var poses = new float[steps, Outputs];
            for (int t = 0; t < steps; t++)
                for (int channel = 0; channel < Outputs; channel++)
                    poses[t, channel] = Smooth(values, channel * steps, steps, t);
            return poses;
        }

        internal static Quaternion[] ProjectTrack(float[,] poses)
        {
            int steps = poses.GetLength(0);
            var rotations = new Quaternion[steps * PredictedJoints];
            for (int t = 0; t < steps; t++)
                for (int joint = 0; joint < PredictedJoints; joint++)
                    rotations[t * PredictedJoints + joint] = Project(poses, t, joint * 6);
            return rotations;
        }

        internal Quaternion[] Predict(float[,] features, float[] condition) =>
            ProjectTrack(Predict6D(features, condition));

        internal Quaternion[] Generate(float[,] features, int frames, float[] condition = null)
        {
            if (frames < 1)
                throw new ArgumentOutOfRangeException(nameof(frames));
            return Playback(features, frames, Predict(features, condition));
        }

        internal Quaternion[] Playback(float[,] features, int frames, Quaternion[] rotations)
        {
            int steps = features.GetLength(0);
            if (frames < 1 || frames > int.MaxValue / RigJoints || rotations.Length != steps * PredictedJoints)
                throw new ArgumentException("Invalid speech playback dimensions.");
            var activity = new float[steps];
            for (int t = 0; t < steps; t++)
            {
                float peak = 0;
                for (int i = Math.Max(0, t - 6); i <= Math.Min(steps - 1, t + 6); i++)
                    peak = Mathf.Max(peak, features[i, 0]);
                activity[t] = Mathf.SmoothStep(0, 1, peak / .35f);
            }
            var poses = new Quaternion[frames * RigJoints];
            int fade = Math.Min(24, Math.Max(1, frames / 3));
            // Ease across speech boundaries so a hard edit in the waveform
            // cannot change the pose by the entire silence blend in one frame.
            var gains = new float[steps];
            for (int t = 0; t < steps; t++)
                for (int k = -4; k <= 4; k++)
                    gains[t] += (5 - Math.Abs(k)) * activity[Math.Clamp(t + k, 0, steps - 1)] / 25f;
            for (int frame = 0; frame < frames; frame++)
            {
                int offset = frame * RigJoints;
                Array.Copy(rest, 0, poses, offset, RigJoints);
                int edge = Math.Min(frame, frames - 1 - frame);
                // The 15 Hz target samples are centered on 60 Hz frames 2, 6, 10, ...
                float time = Mathf.Clamp((frame - 2) / 4f, 0, steps - 1);
                int first = (int)time;
                int second = Math.Min(first + 1, steps - 1);
                float amount = Mathf.Lerp(gains[first], gains[second], time - first) *
                    Mathf.SmoothStep(0, 1, (float)edge / fade);
                if (amount == 0)
                    continue;
                for (int i = 0; i < PredictedJoints; i++)
                {
                    var local = Quaternion.Slerp(rotations[first * PredictedJoints + i],
                        rotations[second * PredictedJoints + i], time - first);
                    int joint = joints[i];
                    poses[offset + joint] = Quaternion.Slerp(rest[joint], local, amount);
                }
            }
            return poses;
        }

        private static Quaternion Project(float[,] values, int t, int index)
        {
            var x = new Vector3(values[t, index], values[t, index + 1], values[t, index + 2]);
            var y = new Vector3(values[t, index + 3], values[t, index + 4], values[t, index + 5]);
            if (!float.IsFinite(x.sqrMagnitude) || !float.IsFinite(y.sqrMagnitude))
                throw new InvalidDataException("Nonfinite predicted rotation.");
            x = x.sqrMagnitude > 1e-12f ? x / x.magnitude : Vector3.right;
            y -= Vector3.Dot(x, y) * x;
            if (y.sqrMagnitude <= 1e-12f)
            {
                // Use the least aligned coordinate axis, matching rotation_6d_to_matrix.
                int axis = Mathf.Abs(x.x) <= Mathf.Abs(x.y) ? 0 : 1;
                if (Mathf.Abs(x.z) < Mathf.Abs(x[axis]))
                    axis = 2;
                y = Vector3.zero;
                y[axis] = 1;
                y -= x[axis] * x;
            }
            y /= y.magnitude;
            // LookRotation takes basis columns. Invert the row basis, then reflect Z.
            var source = Quaternion.Inverse(Quaternion.LookRotation(Vector3.Cross(x, y), y));
            return new Quaternion(-source.x, -source.y, source.z, source.w);
        }
    }
}
