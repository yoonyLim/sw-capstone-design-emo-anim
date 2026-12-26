using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

namespace EmoAnimLab
{
    // Match speech emphasis to paired, reconstructed BEAT gestures at load time.
    // The resulting pose track can be sampled at any time, including while muted.
    internal sealed class SpeechGestures
    {
        public const int Fps = 60;
        private const int Joints = 75;
        private const int Frames = 2 * Fps;
        private const int Bins = 20;
        private const int FramesPerBin = Frames / Bins;
        private const uint Magic = 0x324c5347; // GSL2
        private readonly Quaternion[] rest;
        private readonly Gesture[] library;

        private sealed class Gesture
        {
            public float Intensity;
            public float[] Speech;
            public Quaternion[] Poses;
        }

        public SpeechGestures(TextAsset asset)
        {
            if (asset == null)
                throw new InvalidDataException("Missing gesture library. Run the gesture library exporter.");
            using var reader = new BinaryReader(new MemoryStream(asset.bytes));
            if (reader.ReadUInt32() != Magic)
                throw new InvalidDataException("Unrecognized gesture library.");
            int count = reader.ReadInt32();
            if (count < 1 || count > 1024 || reader.ReadInt32() != Frames || reader.ReadInt32() != Joints ||
                reader.BaseStream.Length != 16 + Joints * 16L + count * (84L + Frames * Joints * 16L))
                throw new InvalidDataException("Invalid gesture library dimensions.");
            rest = ReadPoses(reader, 1);
            library = new Gesture[count];
            for (int i = 0; i < count; i++)
            {
                float intensity = reader.ReadSingle();
                if (!float.IsFinite(intensity) || intensity < 0 || intensity > 1)
                    throw new InvalidDataException("Invalid gesture intensity.");
                var envelope = new float[Bins];
                for (int bin = 0; bin < Bins; bin++)
                {
                    envelope[bin] = reader.ReadSingle();
                    if (!float.IsFinite(envelope[bin]))
                        throw new InvalidDataException("Invalid speech envelope.");
                }
                Normalize(envelope);
                library[i] = new Gesture { Intensity = intensity, Speech = envelope, Poses = ReadPoses(reader, Frames) };
            }
        }

        private static Quaternion[] ReadPoses(BinaryReader reader, int frames)
        {
            var rotations = new Quaternion[frames * Joints];
            for (int i = 0; i < rotations.Length; i++)
                rotations[i] = MotionComparison.ReadRotation(reader);
            return rotations;
        }

        // Match the exporter's 100 ms RMS measurements. Average channel power
        // so opposite phase stereo recordings still produce movement.
        public static float[] Envelope(AudioClip clip)
        {
            int rate = clip.frequency;
            int channels = clip.channels;
            int samples = clip.samples;
            var levels = new float[(int)((samples * 10L + rate - 1) / rate)];
            var buffer = new float[Math.Min(samples, (rate + 9) / 10) * channels];
            for (int i = 0; i < levels.Length; i++)
            {
                int first = i * rate / 10;
                int last = Math.Min(samples, (i + 1) * rate / 10);
                int length = (last - first) * channels;
                if (!clip.GetData(buffer, first))
                    throw new IOException("Could not read the audio samples.");
                double power = 0;
                for (int sample = 0; sample < length; sample++)
                    power += buffer[sample] * buffer[sample];
                levels[i] = 10f * Mathf.Log10(Mathf.Max(1e-10f, (float)(power / length)));
            }
            Normalize(levels);
            return levels;
        }

        private static void Normalize(float[] levels)
        {
            var ranked = (float[])levels.Clone();
            Array.Sort(ranked);
            // A robust loud reference keeps isolated clicks from suppressing speech.
            float loud = Mathf.Max(-42, ranked[(int)((ranked.Length - 1) * .95f)], ranked[^1] - 12);
            float floor = Mathf.Max(-62, loud - 30, Mathf.Min(loud - 12, ranked[ranked.Length / 10] + 4));
            for (int i = 0; i < levels.Length; i++)
                levels[i] = Mathf.InverseLerp(floor, loud + 2f, levels[i]);
        }

        private static float At(float[] signal, int bin) =>
            bin < 0 || bin >= signal.Length ? 0 : signal[bin];

        private static List<int> Accents(float[] signal)
        {
            var scores = new float[signal.Length];
            var peaks = new List<int>();
            for (int i = 0; i < signal.Length; i++)
            {
                if (signal[i] < .19f)
                    continue;
                float rise = Mathf.Max(0, signal[i] - At(signal, i - 2));
                scores[i] = signal[i] + .16f * rise + .1f * (At(signal, i - 1) + At(signal, i + 1));
                peaks.Add(i);
            }
            peaks.Sort((a, b) => scores[a] == scores[b] ? a.CompareTo(b) : scores[b].CompareTo(scores[a]));
            var selected = new List<int>();
            var occupied = new bool[signal.Length];
            foreach (int peak in peaks)
            {
                if (occupied[peak])
                    continue;
                selected.Add(peak);
                // Leave at least one second for a complete stroke and crossfade.
                for (int i = Math.Max(0, peak - 9); i <= Math.Min(signal.Length - 1, peak + 9); i++)
                    occupied[i] = true;
            }
            selected.Sort();
            return selected;
        }

        private Gesture Match(float[] signal, int bin, Queue<Gesture> recent)
        {
            float energy = 0;
            for (int i = -3; i <= 3; i++)
                energy += At(signal, bin + i) / 7f;
            float target = Mathf.Clamp01(.55f * energy + .65f * signal[bin] - .27f);
            float best = float.PositiveInfinity;
            Gesture match = null;
            foreach (var gesture in library)
            {
                float distance = 0;
                for (int i = 0; i < Bins; i++)
                {
                    float delta = gesture.Speech[i] - At(signal, bin + i - Bins / 2);
                    distance += delta * delta / Bins;
                }
                float difference = gesture.Intensity - target;
                distance += .8f * difference * difference;
                if (recent.Contains(gesture))
                    distance += .22f;
                if (distance < best)
                {
                    best = distance;
                    match = gesture;
                }
            }
            return match;
        }

        public Quaternion[] Generate(float[] signal, int frames, out int strokes)
        {
            var peaks = Accents(signal);
            strokes = peaks.Count;
            var poses = new Quaternion[frames * Joints];
            var weights = new float[frames];
            var recent = new Queue<Gesture>();
            foreach (int bin in peaks)
            {
                Gesture gesture = Match(signal, bin, recent);
                recent.Enqueue(gesture);
                if (recent.Count > 4)
                    recent.Dequeue();
                int center = bin * FramesPerBin + FramesPerBin / 2;
                for (int local = 0; local < Frames; local++)
                {
                    int frame = center + local - Frames / 2;
                    if (frame < 0 || frame >= frames)
                        continue;
                    int edge = Math.Min(local, Frames - 1 - local);
                    float weight = Mathf.SmoothStep(0, 1, edge / 47f);
                    if (weight <= 0)
                        continue;
                    float fraction = weight / (weight + weights[frame]);
                    for (int joint = 0; joint < Joints; joint++)
                    {
                        int index = frame * Joints + joint;
                        var next = gesture.Poses[local * Joints + joint];
                        poses[index] = weights[frame] == 0 ? next : Quaternion.Slerp(poses[index], next, fraction);
                    }
                    weights[frame] += weight;
                }
            }

            // Use the same stance across pauses and the loop seam. Short clips
            // still have room to reach full motion in the middle.
            int fade = Math.Min(24, Math.Max(1, frames / 3));
            for (int frame = 0; frame < frames; frame++)
            {
                int edge = Math.Min(frame, frames - 1 - frame);
                float active = Mathf.SmoothStep(0, 1, weights[frame] / .83f) *
                    Mathf.SmoothStep(0, 1, (float)edge / fade);
                for (int joint = 0; joint < Joints; joint++)
                {
                    int index = frame * Joints + joint;
                    poses[index] = active == 0 || joint == 0 || joint >= 63
                        ? rest[joint] : Quaternion.Slerp(rest[joint], poses[index], active);
                }
            }
            return poses;
        }
    }
}
