using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

namespace EmoAnimLab
{
    // Keep feature order and normalization in sync with limb_training/speech_features.py.
    internal static class SpeechFeatures
    {
        internal const int Count = 12;
        internal const int Fps = 15;
        private const int Rate = 16000;
        private const int Size = 1024;
        private static readonly int[] Edges = { 4, 10, 16, 32, 64, 128, 256, 480 };
        private static readonly double[] Window = new double[Size];
        private static readonly double[] Cosines = new double[Size / 2];
        private static readonly double[] Sines = new double[Size / 2];
        private static readonly double BandScale;

        static SpeechFeatures()
        {
            double sum = 0;
            for (int i = 0; i < Size; i++)
            {
                Window[i] = .5 - .5 * Math.Cos(2 * Math.PI * i / (Size - 1));
                sum += Window[i] * Window[i];
            }
            BandScale = 2.0 / (Size * sum);
            for (int i = 0; i < Size / 2; i++)
            {
                Cosines[i] = Math.Cos(2 * Math.PI * i / Size);
                Sines[i] = Math.Sin(2 * Math.PI * i / Size);
            }
        }

        internal static float[,] Extract(AudioClip clip)
        {
            int samples = clip.samples;
            int channels = clip.channels;
            int rate = clip.frequency;
            int frames = (int)((samples * (long)Fps + rate - 1) / rate);
            int size = (int)((samples * (long)Rate + rate - 1) / rate);
            var result = new float[frames, Count];
            var db = new double[frames];
            var real = new double[Size];
            var imaginary = new double[Size];
            // GetData wraps at the end of a clip. Read only the valid portion
            // of each buffer in Frame(), zero padding beyond either boundary.
            var buffer = new float[Math.Min(samples, (Size * rate + Rate - 1) / Rate + 2) * channels];
            for (int frame = 0; frame < frames; frame++)
            {
                int first = frame * Rate / Fps;
                int last = Math.Min((frame + 1) * Rate / Fps, size);
                int start = (first + last) / 2 - Size / 2;
                Frame(clip, buffer, start, size, real);
                double mean = 0;
                for (int i = 0; i < Size; i++)
                    mean += real[i] / Size;
                int crossings = 0;
                double power = 0;
                bool previous = false;
                for (int i = 0; i < Size; i++)
                {
                    double value = real[i] - mean;
                    power += value * value;
                    if (i > 0 && previous != (value < 0))
                        crossings++;
                    previous = value < 0;
                    real[i] = value * Window[i];
                    imaginary[i] = 0;
                }
                db[frame] = Decibels(power / Size);
                result[frame, 2] = crossings / (Size - 1f);
                Spectrum(real, imaginary, result, frame);
            }
            Normalize(db, result);
            return result;
        }

        private static void Frame(AudioClip clip, float[] buffer, int start, int size, double[] output)
        {
            int rate = clip.frequency;
            int channels = clip.channels;
            int samples = clip.samples;
            int offset = (int)(Math.Max(0, start) * (long)rate / Rate);
            if (!clip.GetData(buffer, offset))
                throw new IOException("Cannot read speech audio.");
            if (channels == 2)
            {
                int valid = Math.Min(samples - offset, buffer.Length / 2);
                double total = 0, mixed = 0;
                for (int i = 0; i < valid; i++)
                {
                    double a = buffer[2 * i], b = buffer[2 * i + 1];
                    total += a * a + b * b;
                    mixed += (a + b) * (a + b);
                }
                // Preserve a signal in recordings that cancel when downmixed.
                for (int i = 0; i < valid; i++)
                    buffer[i] = mixed < .001 * total ? buffer[2 * i] : (buffer[2 * i] + buffer[2 * i + 1]) * .5f;
            }
            for (int i = 0; i < Size; i++)
            {
                int sample = start + i;
                if (sample < 0 || sample >= size)
                {
                    output[i] = 0;
                    continue;
                }
                double position = sample * (long)rate / (double)Rate;
                int left = (int)position;
                int right = Math.Min(samples - 1, left + 1);
                double a = buffer[left - offset], b = buffer[right - offset];
                output[i] = a + (position - left) * (b - a);
            }
        }

        private static double Decibels(double power) => 10 * Math.Log10(Math.Max(1e-10, power));

        private static void Spectrum(double[] real, double[] imaginary, float[,] result, int frame)
        {
            Transform(real, imaginary);
            for (int i = 0; i < Size; i++)
            {
                real[i] = real[i] * real[i] + imaginary[i] * imaginary[i];
                imaginary[i] = 0;
            }
            for (int band = 0; band < Edges.Length - 1; band++)
            {
                double power = 0;
                for (int i = Edges[band]; i < Edges[band + 1]; i++)
                    power += real[i];
                result[frame, band + 5] = (float)Decibels(power * BandScale);
            }
            // For a real, even power spectrum the forward FFT also yields
            // autocorrelation, up to a scale that cancels in the ratio.
            Transform(real, imaginary);
            int lag = 36;
            for (int i = 37; i <= 228; i++)
                if (real[i] > real[lag])
                    lag = i;
            result[frame, 3] = Mathf.Clamp01((float)(real[lag] / Math.Max(real[0], 1e-10 * Size)));
            result[frame, 4] = (float)Math.Log((double)Rate / lag, 2);
        }

        private static void Normalize(double[] db, float[,] result)
        {
            var ranked = (double[])db.Clone();
            Array.Sort(ranked);
            int n = ranked.Length;
            double loud = Math.Max(-42, Math.Max(ranked[(int)((n - 1) * .95)], ranked[n - 1] - 12));
            double floor = Math.Max(-62, Math.Max(loud - 30, Math.Min(loud - 12, ranked[n / 10] + 4)));
            var voiced = new List<float>();
            for (int i = 0; i < n; i++)
            {
                float level = Mathf.Clamp01((float)((db[i] - floor) / (loud + 2 - floor)));
                result[i, 0] = level;
                result[i, 1] = i == 0 ? 0 : level - result[i - 1, 0];
                if (level >= .12f && result[i, 3] >= .30f)
                    voiced.Add(result[i, 4]);
                else
                    result[i, 4] = 0;
                result[i, 2] *= level;
                result[i, 3] *= level;
                for (int band = 5; band < Count; band++)
                    result[i, band] = level * Mathf.Clamp01((float)((result[i, band] - loud + 50) / 50));
            }
            if (voiced.Count == 0)
                return;
            voiced.Sort();
            float median = .5f * (voiced[(voiced.Count - 1) / 2] + voiced[voiced.Count / 2]);
            for (int i = 0; i < n; i++)
                if (result[i, 4] != 0)
                    result[i, 4] = result[i, 0] * Mathf.Clamp(result[i, 4] - median, -1, 1);
        }

        // In-place radix-2 FFT with reusable lookup tables and scratch arrays.
        internal static void Transform(double[] real, double[] imaginary)
        {
            for (int i = 1, j = 0; i < Size; i++)
            {
                int bit = Size / 2;
                while ((j & bit) != 0)
                {
                    j ^= bit;
                    bit >>= 1;
                }
                j ^= bit;
                if (i >= j)
                    continue;
                (real[i], real[j]) = (real[j], real[i]);
                (imaginary[i], imaginary[j]) = (imaginary[j], imaginary[i]);
            }
            for (int width = 2; width <= Size; width *= 2)
            {
                int half = width / 2;
                for (int start = 0; start < Size; start += width)
                {
                    for (int i = 0; i < half; i++)
                    {
                        int a = start + i, b = a + half;
                        int phase = i * Size / width;
                        double x = real[b] * Cosines[phase] + imaginary[b] * Sines[phase];
                        double y = imaginary[b] * Cosines[phase] - real[b] * Sines[phase];
                        real[b] = real[a] - x;
                        imaginary[b] = imaginary[a] - y;
                        real[a] += x;
                        imaginary[a] += y;
                    }
                }
            }
        }
    }
}
