using System;
using System.IO;
using UnityEngine;

namespace EmoAnimLab
{
    // IDs 0–7 follow the BEAT training class order. Automatic uses the separate
    // learned vector model, so a user-provided label is never needed in that mode.
    public enum EmotionInput
    {
        Automatic = -1, Neutral, Happiness, Anger, Sadness, Contempt, Surprise, Fear, Disgust
    }

    internal sealed class EmotionPair
    {
        private readonly DirectSpeech control = new DirectSpeech(Resources.Load<TextAsset>("paired_audio"));
        private readonly DirectSpeech inferred = new DirectSpeech(Resources.Load<TextAsset>("paired_embedding"));
        private readonly DirectSpeech labeled = new DirectSpeech(Resources.Load<TextAsset>("paired_oracle"));
        private readonly EmotionEncoder encoder = new EmotionEncoder(Resources.Load<TextAsset>("emotion_encoder"));
        private readonly SeparatedSpeech separated = new SeparatedSpeech(Resources.Load<TextAsset>("separated"));
        private readonly LimbSpeech limb = new LimbSpeech(Resources.Load<TextAsset>("limb_specific"));
        internal static readonly float[] Zero = new float[DirectSpeech.CodeSize];

        internal sealed class Recording
        {
            internal float[,] Features;
            internal int Frames;
            internal float[] Code;
            internal Quaternion[] AudioOnly;
            internal Quaternion[] Automatic;
            internal Quaternion[] Separated;
            internal Quaternion[] Limb;
            internal Quaternion[] Original;
        }

        internal Recording Prepare(AudioClip clip)
        {
            var r = new Recording
            {
                Frames = (int)((clip.samples * 60L + clip.frequency - 1) / clip.frequency),
                Features = SpeechFeatures.Extract(clip),
                Code = encoder.Encode(clip)
            };
            r.AudioOnly = control.Generate(r.Features, r.Frames, Zero);
            r.Automatic = inferred.Generate(r.Features, r.Frames, r.Code);
            return r;
        }

        internal static float[] OneHot(EmotionInput choice)
        {
            if ((int)choice < 0 || (int)choice > (int)EmotionInput.Disgust)
                throw new ArgumentOutOfRangeException(nameof(choice));
            var vector = new float[DirectSpeech.CodeSize];
            vector[(int)choice] = 1;
            return vector;
        }

        internal Quaternion[] Conditioned(Recording r, EmotionInput choice) =>
            choice == EmotionInput.Automatic ? r.Automatic :
                labeled.Generate(r.Features, r.Frames, OneHot(choice));

        internal Quaternion[] Separate(Recording r) =>
            r.Separated ??= separated.Generate(control, r.Features, r.Frames, r.Code);

        internal Quaternion[] PerPart(Recording r) =>
            r.Limb ??= limb.Generate(control, separated, r.Features, r.Frames, r.Code);

#if UNITY_EDITOR
        private static void CheckTrack(TextAsset fixture, uint magic, string name, int steps, Quaternion[] generated)
        {
            if (fixture == null)
                throw new InvalidDataException($"Missing {name} parity fixture.");
            using var reference = new BinaryReader(new MemoryStream(fixture.bytes));
            if (reference.ReadUInt32() != magic || reference.ReadInt32() != steps || generated.Length != steps * 16)
                throw new InvalidDataException($"Invalid {name} parity data.");
            float maxError = 0;
            foreach (var local in generated)
            {
                var d = local * Quaternion.Inverse(MotionComparison.ReadRotation(reference));
                float angle = 2 * Mathf.Atan2(new Vector3(d.x, d.y, d.z).magnitude, Mathf.Abs(d.w)) * Mathf.Rad2Deg;
                if (!float.IsFinite(angle))
                    throw new InvalidDataException($"Nonfinite {name} rotation error.");
                maxError = Mathf.Max(maxError, angle);
            }
            if (maxError > .05f || reference.BaseStream.Position != reference.BaseStream.Length)
                throw new InvalidDataException($"{name} parity error {maxError:F6} degrees");
            Debug.Log($"{name} passed {generated.Length} joint rotations, max Python error {maxError:F6} degrees.");
        }

        internal void Verify(AudioClip demo, TextAsset parity, TextAsset separatedParity, TextAsset limbParity)
        {
            if (parity == null)
                throw new InvalidDataException("Run limb_training.export_emotion_unity first.");
            var timer = System.Diagnostics.Stopwatch.StartNew();
            var r = Prepare(demo);
            timer.Stop();
            using var reader = new BinaryReader(new MemoryStream(parity.bytes));
            if (reader.ReadUInt32() != 0x31504D45 || reader.ReadInt32() != r.Features.GetLength(0))
                throw new InvalidDataException("Unexpected EMP1 fixture or demo length.");
            float error = 0;
            foreach (float value in r.Code)
                error = Mathf.Max(error, Mathf.Abs(value - reader.ReadSingle()));
            if (!float.IsFinite(error) || error > .0001f)
                throw new InvalidDataException($"Demo embedding mismatch {error:G6}");
            Debug.Log($"Emotion WAV parity passed. Max vector error {error:G6}, two-track preparation {timer.ElapsedMilliseconds} ms.");
            var nets = new[] { control, inferred, labeled, labeled };
            var codes = new[] { Zero, r.Code, OneHot(EmotionInput.Happiness), OneHot(EmotionInput.Sadness) };
            var titles = new[] { "Audio", "Automatic", "Happiness", "Sadness" };
            for (int i = 0; i < nets.Length; i++)
            {
                var output = nets[i].Predict(r.Features, codes[i]);
                float max = 0;
                foreach (var local in output)
                {
                    var delta = local * Quaternion.Inverse(MotionComparison.ReadRotation(reader));
                    var xyz = new Vector3(delta.x, delta.y, delta.z);
                    max = Mathf.Max(max, 2 * Mathf.Atan2(xyz.magnitude, Mathf.Abs(delta.w)) * Mathf.Rad2Deg);
                }
                if (!float.IsFinite(max) || max > .05f)
                    throw new InvalidDataException($"{titles[i]} differs from Python by {max:F6} degrees");
                Debug.Log($"Emotion model {titles[i]} passed {output.Length} joint rotations, max Python error {max:F6} degrees.");
            }
            if (reader.BaseStream.Position != reader.BaseStream.Length)
                throw new InvalidDataException("Unexpected trailing parity data");
            int steps = r.Features.GetLength(0);
            CheckTrack(separatedParity, 0x31565053, "Separated", steps, separated.Predict(control, r.Features, r.Code));
            CheckTrack(limbParity, 0x3156504C, "Limb-specific", steps, limb.Predict(separated, r.Features, r.Code));
            Separate(r);
            PerPart(r);
            var silent = AudioClip.Create("Silence", 32000, 1, 16000, false);
            try
            {
                var rest = Prepare(silent);
                Separate(rest);
                PerPart(rest);
                for (int f = 0; f < r.Frames; f++)
                    for (int j = 0; j < 75; j++)
                    {
                        bool fixedJoint = !(j is >= 1 and <= 12 or >= 36 and <= 39);
                        int k = f * 75 + j;
                        if ((fixedJoint || f == 0 || f == r.Frames - 1) &&
                            (!r.AudioOnly[k].Equals(rest.AudioOnly[j]) || !r.Automatic[k].Equals(rest.Automatic[j]) ||
                             !r.Separated[k].Equals(rest.Separated[j]) || !r.Limb[k].Equals(rest.AudioOnly[j])))
                            throw new InvalidDataException("Stance or loop boundary moved.");
                        if (f < rest.Frames && (!rest.Automatic[k].Equals(rest.Automatic[j]) ||
                            !rest.AudioOnly[k].Equals(rest.AudioOnly[j]) || !rest.Separated[k].Equals(rest.Separated[j]) ||
                            !rest.Limb[k].Equals(rest.AudioOnly[j])))
                            throw new InvalidDataException("Silent input moved.");
                    }
                Debug.Log("Emotion comparison silence, stance and loop passed.");
            }
            finally { UnityEngine.Object.DestroyImmediate(silent); }
        }

        private static void WriteTracks(string path, int frames, params Quaternion[][] tracks)
        {
            using var stream = new BinaryWriter(File.Create(path));
            stream.Write(frames);
            foreach (var poses in tracks)
                for (int f = 0; f < frames; f++)
                    for (int j = 0; j < 16; j++)
                    {
                        Quaternion q = poses[75 * f + (j < 12 ? j + 1 : j + 24)];
                        stream.Write(q.x);
                        stream.Write(q.y);
                        stream.Write(q.z);
                        stream.Write(q.w);
                    }
        }

        internal void WritePanel(string directory)
        {
            var original = new DirectSpeech(Resources.Load<TextAsset>("direct_speech"));
            int processed = 0;
            foreach (var row in File.ReadAllLines(Path.Combine(directory, "inputs.tsv")))
            {
                var fields = row.Split('\t');
                if (fields.Length != 3 || !int.TryParse(fields[0], out int index) || index != processed)
                    throw new InvalidDataException("Invalid evaluation panel index.");
                var clip = WavInput.Load(fields[2]);
                try
                {
                    var timer = System.Diagnostics.Stopwatch.StartNew();
                    var pair = Prepare(clip);
                    Separate(pair);
                    PerPart(pair);
                    timer.Stop();
                    WriteTracks(Path.Combine(directory, index + ".limb.bin"), pair.Frames, pair.Limb);
                    WriteTracks(Path.Combine(directory, index + ".separated.bin"), pair.Frames, pair.Separated);
                    WriteTracks(Path.Combine(directory, index + ".bin"), pair.Frames, pair.AudioOnly, pair.Automatic);
                    WriteTracks(Path.Combine(directory, index + ".legacy.bin"), pair.Frames,
                        original.Generate(pair.Features, pair.Frames));
                    Debug.Log($"Motion panel {index} {fields[1]} frames={pair.Frames} ms={timer.ElapsedMilliseconds}");
                    processed++;
                }
                finally { UnityEngine.Object.DestroyImmediate(clip); }
            }
            if (processed != 24)
                throw new InvalidDataException("Incomplete motion panel.");
        }
#endif
    }
}
