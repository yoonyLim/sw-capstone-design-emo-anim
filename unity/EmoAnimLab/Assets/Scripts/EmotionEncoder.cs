using System;
using System.IO;
using UnityEngine;

namespace EmoAnimLab
{
    // Frozen classifier trunk and training statistics from limb_training/emotion_inputs.py.
    // One global style vector is extracted at load time from three 3-second excerpts.
    internal sealed class EmotionEncoder
    {
        private const int Rate = 16000, Segment = Rate * 3, Clips = 3;
        private const int WindowSize = 400, Hop = 160, Frames = (Segment - WindowSize) / Hop + 1;
        private const int Bins = 257, Bands = 32, Coefficients = 20;
        private const int Inputs = 179, Hidden = 128, Width = 64;
        private readonly float[] bank, featureMean, featureScale, w1, b1, w2, b2, codeMean, codeScale;
        private readonly float[] window = new float[WindowSize];
        private readonly double[] cosine = new double[Coefficients * Bands];

        internal EmotionEncoder(TextAsset weights)
        {
            if (weights == null)
                throw new InvalidDataException("Missing emotion encoder weights.");
            using var reader = new BinaryReader(new MemoryStream(weights.bytes));
            if (reader.ReadUInt32() != 0x31434D45 || reader.ReadInt32() != Inputs) // EMC1
                throw new InvalidDataException("Incompatible emotion encoder.");
            bank = Read(reader, Bins * Bands);
            featureMean = Read(reader, Inputs);
            featureScale = Read(reader, Inputs, true);
            w1 = Read(reader, Hidden * Inputs);
            b1 = Read(reader, Hidden);
            w2 = Read(reader, Width * Hidden);
            b2 = Read(reader, Width);
            codeMean = Read(reader, Width);
            codeScale = Read(reader, Width, true);
            if (reader.BaseStream.Position != reader.BaseStream.Length)
                throw new InvalidDataException("Unexpected emotion encoder size.");
            for (int i = 0; i < WindowSize; i++)
                window[i] = (float)(.5 - .5 * Math.Cos(2 * Math.PI * i / (WindowSize - 1)));
            for (int i = 0; i < Coefficients; i++)
                for (int j = 0; j < Bands; j++)
                    cosine[i * Bands + j] = Math.Cos(Math.PI * i * (j + .5) / Bands)
                        * Math.Sqrt((i == 0 ? 1.0 : 2.0) / Bands);
        }

        private static float[] Read(BinaryReader reader, int count, bool positive = false)
        {
            var data = new float[count];
            for (int i = 0; i < count; i++)
            {
                data[i] = reader.ReadSingle();
                if (!float.IsFinite(data[i]) || (positive && data[i] <= 0))
                    throw new InvalidDataException("Invalid emotion encoder parameters.");
            }
            return data;
        }

        internal float[] Encode(AudioClip clip)
        {
            if (clip == null || clip.samples < 1 || clip.frequency < 1 || clip.channels is < 1 or > 2)
                throw new ArgumentException("Expected a nonempty mono or stereo recording.");
            int up = Rate, down = clip.frequency;
            int a = up, b = down;
            while (b != 0)
                (a, b) = (b, a % b);
            up /= a;
            down /= a;
            float[] filter = up == down ? null : LowPass(up, down);
            int size = (int)(((long)clip.samples * up + down - 1) / down);
            // Replicate clip_starts on the entire zero-padded waveform, including its endpoint.
            int length = Math.Max(Segment, size);
            int choices = Math.Min(length, (int)Math.Floor(length / (double)Rate * Rate)) - Segment + 1;
            var pooled = new float[Width];
            for (int part = 0; part < Clips; part++)
            {
                int start = (2 * part + 1) * choices / (2 * Clips);
                var segment = Excerpt(clip, start, size, up, down, filter);
                var x = Features(segment);
                for (int j = 0; j < Inputs; j++)
                    x[j] = Math.Clamp((x[j] - featureMean[j]) / featureScale[j], -8f, 8f);
                float[] code = DenseGelu(DenseGelu(x, w1, b1), w2, b2);
                for (int j = 0; j < Width; j++)
                    pooled[j] += code[j];
            }
            for (int j = 0; j < Width; j++)
            {
                pooled[j] = (pooled[j] / Clips - codeMean[j]) / codeScale[j] / 8;
                if (!float.IsFinite(pooled[j]))
                    throw new InvalidDataException("Nonfinite emotion vector.");
            }
            return pooled;
        }

        // Reproduce scipy.signal.resample_poly's symmetric sinc filter with Kaiser beta 5.
        // Computing just the excerpt bins avoids buffering a whole upsampled file.
        private static float[] LowPass(int up, int down)
        {
            int rate = Math.Max(up, down), radius = 10 * rate;
            var h = new double[radius + 1];
            double total = 0;
            for (int i = 0; i <= radius; i++)
            {
                double t = i / (double)radius;
                double z = 6.25 * (1 - t * t);
                double term = 1, sum = 1;
                for (int k = 1; k <= 20; k++)
                {
                    term *= z / (k * k);
                    sum += term;
                    if (term < 1e-16)
                        break;
                }
                double x = Math.PI * i / rate;
                h[i] = sum * (i == 0 ? 1 : Math.Sin(x) / x);
                total += h[i] * (i == 0 ? 1 : 2);
            }
            var filter = new float[h.Length];
            for (int i = 0; i < h.Length; i++)
                filter[i] = (float)(h[i] / total) * up;
            return filter;
        }

        private static float[] Excerpt(AudioClip clip, int start, int size, int up, int down, float[] filter)
        {
            int count = Math.Min(Segment, size - start);
            int radius = filter == null ? 0 : filter.Length - 1;
            int begin = (int)Math.Max(0L, ((long)start * down - radius + up - 1) / up);
            int end = (int)Math.Min(clip.samples, ((long)(start + count - 1) * down + radius) / up + 1);
            var samples = new float[(end - begin) * clip.channels];
            if (!clip.GetData(samples, begin))
                throw new IOException("Could not read emotion analysis segment.");
            if (clip.channels == 2)
                for (int i = 0; i < end - begin; i++)
                    samples[i] = (samples[2 * i] + samples[2 * i + 1]) * .5f;
            var output = new float[Segment];
            if (filter == null)
            {
                Array.Copy(samples, output, count);
                return output;
            }
            for (int i = 0; i < count; i++)
            {
                long center = (long)(start + i) * down;
                int first = (int)Math.Max(begin, (center - radius + up - 1) / up);
                int last = (int)Math.Min(end - 1, (center + radius) / up);
                int offset = (int)(center - (long)first * up);
                float value = 0;
                for (int j = first; j <= last; j++, offset -= up)
                    value += samples[j - begin] * filter[Math.Abs(offset)];
                output[i] = value;
            }
            return output;
        }

        private float[] Features(float[] input)
        {
            var energy = new double[Frames];
            var crossings = new double[Frames];
            var pitch = new double[(Frames + 1) / 2];
            int voiced = 0;
            double strengthSum = 0;
            var mfcc = new double[Coefficients * Frames];
            var mel = new double[Bands * Frames];
            var real = new double[1024];
            var imaginary = new double[1024];
            for (int frame = 0; frame < Frames; frame++)
            {
                int start = frame * Hop, changes = 0;
                double mean = 0, power = 0;
                for (int i = start; i < start + WindowSize; i++)
                {
                    float value = input[i];
                    mean += value;
                    power += value * value;
                    if (i > start && (value < 0) != (input[i - 1] < 0))
                        changes++;
                }
                energy[frame] = Math.Log(Math.Max(1e-8, power / WindowSize));
                crossings[frame] = changes / (WindowSize - 1.0);
                float center = (float)(mean / WindowSize);
                for (int i = 0; i < WindowSize; i++)
                    real[i] = (input[start + i] - center) * window[i];
                Array.Clear(real, WindowSize, real.Length - WindowSize);
                Array.Clear(imaginary, 0, imaginary.Length);
                SpeechFeatures.Transform(real, imaginary);
                for (int i = 0; i < real.Length; i++)
                {
                    real[i] = real[i] * real[i] + imaginary[i] * imaginary[i];
                    imaginary[i] = 0;
                }
                // Even 1024-point FFT bins are the exact 512-point spectrum of the same frame.
                for (int band = 0; band < Bands; band++)
                {
                    double sum = 0;
                    for (int k = 0; k < Bins; k++)
                        sum += real[k * 2] * bank[band * Bins + k];
                    mel[band * Frames + frame] = Math.Log(Math.Max(1e-8, sum));
                }
                for (int i = 0; i < Coefficients; i++)
                {
                    double sum = 0;
                    for (int j = 0; j < Bands; j++)
                        sum += mel[j * Frames + frame] * cosine[i * Bands + j];
                    mfcc[i * Frames + frame] = sum;
                }
                if (frame % 2 != 0)
                    continue;
                // The power spectrum is even. A forward FFT yields 1024 times the autocorrelation.
                SpeechFeatures.Transform(real, imaginary);
                int lag = Rate / 450;
                for (int i = lag + 1; i <= Rate / 65; i++)
                    if (real[i] > real[lag])
                        lag = i;
                double strength = real[lag] / Math.Max(1e-8 * real.Length, real[0]);
                strengthSum += strength;
                if (strength >= .28 && energy[frame] >= -11.5)
                    pitch[voiced++] = Math.Log(Rate / (double)lag);
            }

            // Preserve the training order of all 179 features, using population standard deviations.
            var result = new float[Inputs];
            var deltas = new double[Frames - 1];
            for (int i = 0; i < Coefficients; i++)
            {
                int k = i * Frames;
                Stats(mfcc, k, out result[i], out result[20 + i]);
                for (int j = 0; j < deltas.Length; j++)
                    deltas[j] = mfcc[k + j + 1] - mfcc[k + j];
                Stats(deltas, 0, out _, out result[80 + i]);
                Array.Sort(mfcc, k, Frames);
                result[40 + i] = Quantile(mfcc, k, Frames, .10);
                result[60 + i] = Quantile(mfcc, k, Frames, .90);
            }
            for (int i = 0; i < Bands; i++)
                Stats(mel, i * Frames, out result[100 + i], out result[132 + i]);
            Stats(energy, 0, out _, out result[169]);
            Stats(crossings, 0, out result[170], out result[171]);
            result[172] = voiced / (float)pitch.Length;
            result[173] = (float)(strengthSum / pitch.Length);
            Array.Sort(energy);
            Array.Sort(pitch, 0, voiced);
            double[] energyFractions = { .05, .25, .5, .75, .95 };
            double[] pitchFractions = { .1, .25, .5, .75, .9 };
            for (int i = 0; i < energyFractions.Length; i++)
            {
                result[164 + i] = Quantile(energy, 0, Frames, energyFractions[i]);
                if (voiced > 0)
                    result[174 + i] = Quantile(pitch, 0, voiced, pitchFractions[i]);
            }
            return result;
        }

        private static void Stats(double[] data, int offset, out float average, out float std)
        {
            int count = Math.Min(Frames, data.Length - offset);
            double mean = 0, sum = 0;
            for (int i = offset; i < offset + count; i++)
                mean += data[i];
            mean /= count;
            for (int i = offset; i < offset + count; i++)
                sum += (data[i] - mean) * (data[i] - mean);
            average = (float)mean;
            std = (float)Math.Sqrt(sum / count);
        }

        private static float Quantile(double[] sorted, int offset, int count, double fraction)
        {
            double index = fraction * (count - 1);
            int lo = (int)index;
            double a = sorted[offset + lo], b = sorted[offset + (int)Math.Ceiling(index)];
            return (float)(a + (b - a) * (index - lo));
        }

        private static float[] DenseGelu(float[] x, float[] weights, float[] bias)
        {
            var y = new float[bias.Length];
            for (int i = 0; i < y.Length; i++)
            {
                double z = bias[i];
                for (int j = 0; j < x.Length; j++)
                    z += weights[i * x.Length + j] * x[j];
                // GELU uses the normal CDF. The erf approximation has error below 1.5e-7.
                double a = Math.Abs(z) / Math.Sqrt(2);
                double t = 1 / (1 + .3275911 * a);
                double tail = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
                    - .284496736) * t + .254829592) * t) * Math.Exp(-a * a);
                y[i] = (float)(z * .5 * (z < 0 ? tail : 2 - tail));
            }
            return y;
        }
    }
}
