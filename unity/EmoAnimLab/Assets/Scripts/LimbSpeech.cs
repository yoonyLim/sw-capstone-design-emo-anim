using System;
using System.IO;
using UnityEngine;

namespace EmoAnimLab
{
    // The frozen Autoencoder has six streams. Unity displays the 16 upper-body
    // joints, so the export omits unused finger, root and leg decoder outputs.
    internal sealed class LimbSpeech
    {
        private const uint Magic = 0x31424D4C; // LMB1
        private const int Width = 32;
        private const int Codes = 6 * Width;
        private const int MatrixSize = (Codes - Width) * DirectSpeech.CodeSize;
        private readonly float[] inputMean, inputStd, codeMean, codeStd, scales, shifts;
        private readonly float gain;
        private readonly DirectSpeech.Layer[] audio = new DirectSpeech.Layer[7];
        private readonly DirectSpeech.Layer[,] decoders = new DirectSpeech.Layer[3, 3];

        internal LimbSpeech(TextAsset asset)
        {
            if (asset == null)
                throw new InvalidDataException("Missing limb speech weights.");
            using var reader = new BinaryReader(new MemoryStream(asset.bytes));
            if (reader.ReadUInt32() != Magic || reader.ReadInt32() != audio.Length)
                throw new InvalidDataException("Expected a seven-layer LMB1 backbone.");
            inputMean = DirectSpeech.ReadValues(reader, SpeechFeatures.Count);
            inputStd = DirectSpeech.ReadValues(reader, SpeechFeatures.Count, true);
            for (int i = 0; i < audio.Length; i++)
            {
                audio[i] = new DirectSpeech.Layer(reader, i == 0 ? SpeechFeatures.Count : 64);
                if (audio[i].Channels != (i == audio.Length - 1 ? Codes : 64))
                    throw new InvalidDataException("Invalid speech-to-code layer width.");
            }
            codeMean = DirectSpeech.ReadValues(reader, Codes);
            codeStd = DirectSpeech.ReadValues(reader, Codes, true);
            gain = DirectSpeech.ReadValues(reader, 1, true)[0];
            scales = DirectSpeech.ReadValues(reader, MatrixSize);
            shifts = DirectSpeech.ReadValues(reader, MatrixSize);
            for (int part = 0; part < 3; part++)
            {
                int channels = part == 0 ? 48 : 24;
                for (int layer = 0; layer < 3; layer++)
                {
                    var decoder = new DirectSpeech.Layer(reader, layer == 0 ? 2 * Width : Width);
                    if (decoder.Channels != (layer == 2 ? channels : Width))
                        throw new InvalidDataException("Unexpected limb decoder shape.");
                    decoders[part, layer] = decoder;
                }
            }
            if (reader.BaseStream.Position != reader.BaseStream.Length)
                throw new InvalidDataException("Trailing data in LMB1 model.");
        }

        private void Adapt(float[] z, int steps, float[] code)
        {
            // Keep the shared stream unconditioned. Scale each of the 160 part
            // channels around its own clip mean before undoing normalization.
            for (int c = 0; c < Codes; c++)
            {
                int start = c * steps;
                int end = start + steps;
                if (c >= Width)
                {
                    int row = (c - Width) * DirectSpeech.CodeSize;
                    float scale = 0, shift = 0;
                    for (int k = 0; k < code.Length; k++)
                    {
                        scale += scales[row + k] * code[k];
                        shift += shifts[row + k] * code[k];
                    }
                    if (!float.IsFinite(scale) || !float.IsFinite(shift))
                        throw new InvalidDataException("Invalid limb conditioning.");
                    scale = Mathf.Exp(Mathf.Clamp(scale, -.45f, .45f));
                    shift = Mathf.Clamp(shift, -.3f, .3f);
                    double total = 0;
                    for (int i = start; i < end; i++)
                        total += z[i];
                    float center = (float)(total / steps);
                    for (int i = start; i < end; i++)
                        z[i] = center + shift + scale * (z[i] - center);
                }
                for (int i = start; i < end; i++)
                    z[i] = z[i] * codeStd[c] + codeMean[c];
            }
        }

        // The 6D representation stores the first two rows of a rotation matrix.
        // Match rotation_6d_to_matrix before the 15 Hz smoothing and activity pass.
        private static void Orthogonalize(float[] rows, int i, int steps)
        {
            var x = new Vector3(rows[i], rows[i + steps], rows[i + 2 * steps]);
            var y = new Vector3(rows[i + 3 * steps], rows[i + 4 * steps], rows[i + 5 * steps]);
            if (!float.IsFinite(x.sqrMagnitude) || !float.IsFinite(y.sqrMagnitude))
                throw new InvalidDataException("Nonfinite limb rotation.");
            x = x.sqrMagnitude > 1e-12f ? x / x.magnitude : Vector3.right;
            y -= Vector3.Dot(x, y) * x;
            if (y.sqrMagnitude <= 1e-12f)
            {
                int axis = Mathf.Abs(x.x) <= Mathf.Abs(x.y) ? 0 : 1;
                if (Mathf.Abs(x.z) < Mathf.Abs(x[axis]))
                    axis = 2;
                y = Vector3.zero;
                y[axis] = 1;
                y -= x[axis] * x;
            }
            y /= y.magnitude;
            for (int k = 0; k < 3; k++)
            {
                rows[i + k * steps] = x[k];
                rows[i + (k + 3) * steps] = y[k];
            }
        }

        private float[,] Decode(float[] z, int steps)
        {
            var poses = new float[steps, 96];
            int offset = 0;
            // The decoder expects [local, shared], in torso, right arm, left arm order.
            for (int part = 0; part < 3; part++)
            {
                int block = Width * steps;
                var values = new float[2 * block];
                Array.Copy(z, (part + 1) * block, values, 0, block);
                Array.Copy(z, 0, values, block, block);
                for (int layer = 0; layer < 3; layer++)
                {
                    values = decoders[part, layer].Apply(values, steps, false, null, null);
                    if (layer < 2)
                        for (int i = 0; i < values.Length; i++)
                            values[i] /= 1f + Mathf.Exp(-values[i]); // SiLU
                }
                int channels = decoders[part, 2].Channels;
                for (int c = 0; c < channels; c += 6)
                    for (int t = 0; t < steps; t++)
                        Orthogonalize(values, c * steps + t, steps);
                for (int c = 0; c < channels; c++)
                    for (int t = 0; t < steps; t++)
                        poses[t, offset + c] = DirectSpeech.Smooth(values, c * steps, steps, t);
                offset += channels;
            }
            return poses;
        }

        internal Quaternion[] Predict(SeparatedSpeech activity, float[,] features, float[] code)
        {
            if (activity == null)
                throw new ArgumentNullException(nameof(activity));
            if (code == null || code.Length != DirectSpeech.CodeSize || Array.Exists(code, x => !float.IsFinite(x)))
                throw new ArgumentException("Expected a finite 64-dimensional emotion vector.");
            var z = DirectSpeech.Normalize(features, inputMean, inputStd);
            int steps = features.GetLength(0);
            for (int i = 0; i < audio.Length; i++)
                z = audio[i].Apply(z, steps, i < audio.Length - 1, null, null);
            Adapt(z, steps, code);
            return SeparatedSpeech.FilterAndProject(Decode(z, steps), activity.Activity(features), gain);
        }

        internal Quaternion[] Generate(DirectSpeech control, SeparatedSpeech activity,
            float[,] features, int frames, float[] code)
        {
            if (control == null)
                throw new ArgumentNullException(nameof(control));
            if (frames < 1)
                throw new ArgumentOutOfRangeException(nameof(frames));
            return control.Playback(features, frames, Predict(activity, features, code));
        }
    }
}
