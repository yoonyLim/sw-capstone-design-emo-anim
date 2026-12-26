using System;
using System.IO;
using UnityEngine;

namespace EmoAnimLab
{
    public sealed class MotionComparison : MonoBehaviour
    {
        public enum Style { Neutral, Expansive, Subdued }
        public enum ArmScope { Both, Left, Right }
        public enum View { Front, Side, ThreeQuarter }
        public enum SpeechMode { Separated, Emotion, Direct, Clips, Limb }

        private const uint MotionMagic = 0x314f4d45; // EMO1
        private const uint VerificationMagic = 0x31505645; // EVP1
        private const int OriginalLayer = 30;
        private const int StyledLayer = 31;
        private const float VerificationTolerance = .15f;

        public Camera sourceCamera;
        public Transform ground;
        public Light sun;

        private MotionAsset motion;
        private MotionAsset comparison;
        private AudioClip comparisonAudio;
        private SpeechGestures gestures;
        private DirectSpeech direct;
        private EmotionPair pair;
        private EmotionPair.Recording recording;
        private Stage originalStage;
        private Stage styledStage;
        private bool controlsVisible = true;
        private AudioSource audioSource;
        private Vector3 groundCenter;
        private Vector3 front = Vector3.back;
        private float stageHeight;
        private float stageRadius;
        private float playhead;
        private bool initialized;
        private int renderWidth;
        private int renderHeight;

        public bool IsReady => motion != null && string.IsNullOrEmpty(LoadError);
        public string LoadError { get; private set; }
        public bool IsPlaying { get; private set; }
        public bool SoundEnabled { get; private set; }
        public float CurrentTime => playhead;
        public float Duration => IsSpeech ? (float)audioSource.clip.samples / audioSource.clip.frequency
            : motion == null ? 0 : motion.Frames / motion.Fps;
        public bool IsSpeech => motion != null && motion != comparison;
        public SpeechMode Mode { get; private set; } = SpeechMode.Limb;
        public bool ComparingLimb => IsSpeech && Mode == SpeechMode.Limb;
        public bool ComparingSeparated => IsSpeech && Mode == SpeechMode.Separated;
        public bool ComparingEmotion => IsSpeech && Mode == SpeechMode.Emotion;
        public bool OriginalBaseline { get; private set; }
        public bool UseDirect => Mode == SpeechMode.Direct;
        public EmotionInput Condition { get; private set; } = EmotionInput.Automatic;
        public int StrokeCount { get; private set; }
        public float[] SpeechLevels { get; private set; }
        public string ClipName => audioSource.clip.name;
        public int FrameCount => motion == null ? 0 : motion.Frames;
        public float FrameRate => motion == null ? 0 : motion.Fps;
        public Style CurrentStyle { get; private set; } = Style.Expansive;
        public float Strength { get; private set; } = 1f;
        public ArmScope Scope { get; private set; } = ArmScope.Both;
        public View CurrentView { get; private set; } = View.Front;
        public event Action Changed;

        private void Start() => Initialize();

        public void Initialize()
        {
            if (initialized)
                return;
            initialized = true;
            try
            {
                comparison = motion = ReadMotion(Resources.Load<TextAsset>("motion"));
                audioSource = gameObject.AddComponent<AudioSource>();
                comparisonAudio = audioSource.clip = Resources.Load<AudioClip>("comparison_audio");
                audioSource.playOnAwake = false;
                audioSource.loop = true;
                audioSource.spatialBlend = 0;
                if (audioSource.clip == null || Mathf.Abs(audioSource.clip.length - Duration) > 1f / motion.Fps)
                    throw new InvalidDataException("The comparison audio is missing or does not match the timeline.");

                if (FindAnyObjectByType<AudioListener>() == null)
                    gameObject.AddComponent<AudioListener>();
                MeasureStage();
                var rightCamera = new GameObject("Preview Camera").AddComponent<Camera>();
                rightCamera.CopyFrom(sourceCamera);
                originalStage = MakeStage(sourceCamera, "Base pose", OriginalLayer, 0, new Color32(72, 76, 81, 255));
                styledStage = MakeStage(rightCamera, "Adjusted pose", StyledLayer, .5f, new Color32(52, 78, 106, 255));
                UpdateViews();
                DrawPose();
            }
            catch (Exception exception)
            {
                LoadError = exception.Message;
                Debug.LogError($"Motion comparison could not initialize: {LoadError}", this);
            }
            Changed?.Invoke();
        }

        public void OpenSpeech(string path)
        {
            var clip = WavInput.Load(path);
            MotionAsset track;
            EmotionPair.Recording next;
            float[] levels;
            int strokes;
            try
            {
                levels = SpeechGestures.Envelope(clip);
                track = SpeechTrack(clip, levels, Mode, null, EmotionInput.Automatic, out strokes, out next);
            }
            catch
            {
                Destroy(clip);
                throw;
            }
            recording = next;
            Condition = EmotionInput.Automatic;
            SetTrack(track, clip, levels, strokes);
        }

        private MotionAsset SpeechTrack(AudioClip clip, float[] levels, SpeechMode mode, EmotionPair.Recording cached,
            EmotionInput choice, out int strokes, out EmotionPair.Recording ready)
        {
            ready = cached;
            strokes = 0;
            if (mode == SpeechMode.Emotion || mode == SpeechMode.Separated || mode == SpeechMode.Limb)
            {
                pair ??= new EmotionPair();
                ready ??= pair.Prepare(clip);
                if (mode == SpeechMode.Limb)
                    return new MotionAsset(comparison, pair.Separate(ready), ready.Frames, pair.PerPart(ready));
                if (mode == SpeechMode.Separated)
                    return new MotionAsset(comparison, ready.Automatic, ready.Frames, pair.Separate(ready));
                return new MotionAsset(comparison, Baseline(ready, OriginalBaseline), ready.Frames, pair.Conditioned(ready, choice));
            }
            int frames = (int)((clip.samples * 60L + clip.frequency - 1) / clip.frequency);
            Quaternion[] poses;
            if (mode == SpeechMode.Direct)
            {
                direct ??= new DirectSpeech(Resources.Load<TextAsset>("direct_speech"));
                poses = cached == null ? direct.Generate(SpeechFeatures.Extract(clip), frames) : Baseline(cached, true);
            }
            else
            {
                gestures ??= new SpeechGestures(Resources.Load<TextAsset>("gesture_library"));
                poses = gestures.Generate(levels, frames, out strokes);
            }
            return new MotionAsset(comparison, poses, frames);
        }

        public void SetSpeechMode(SpeechMode mode)
        {
            if (!IsSpeech || Mode == mode)
                return;
            var track = SpeechTrack(audioSource.clip, SpeechLevels, mode, recording, Condition, out int strokes, out var ready);
            recording = ready;
            Mode = mode;
            StrokeCount = strokes;
            motion = track;
            MeasureStage();
            UpdateViews();
            DrawPose();
            Changed?.Invoke();
        }

        private Quaternion[] Baseline(EmotionPair.Recording r, bool original)
        {
            if (!original)
                return r.AudioOnly;
            direct ??= new DirectSpeech(Resources.Load<TextAsset>("direct_speech"));
            return r.Original ??= direct.Generate(r.Features, r.Frames);
        }

        public void ToggleBaseline()
        {
            if (!ComparingEmotion)
                return;
            motion = new MotionAsset(comparison, Baseline(recording, !OriginalBaseline), recording.Frames, motion.Reconstruction);
            OriginalBaseline = !OriginalBaseline;
            DrawPose();
            Changed?.Invoke();
        }

        public void SetCondition(EmotionInput choice)
        {
            if (!ComparingEmotion || choice == Condition)
                return;
            motion = new MotionAsset(comparison, motion.Source, recording.Frames, pair.Conditioned(recording, choice));
            Condition = choice;
            DrawPose();
            Changed?.Invoke();
        }

        public void ShowComparison()
        {
            recording = null;
            SetTrack(comparison, comparisonAudio, null, 0);
        }

        private void SetTrack(MotionAsset track, AudioClip clip, float[] levels, int strokes)
        {
            audioSource.Stop();
            if (IsSpeech)
                Destroy(audioSource.clip);
            audioSource.clip = clip;
            motion = track;
            SpeechLevels = levels;
            StrokeCount = strokes;
            IsPlaying = false;
            SoundEnabled = IsSpeech;
            playhead = 0;
            MeasureStage();
            UpdateViews();
            DrawPose();
            Changed?.Invoke();
        }

        public void TogglePlaying() => SetPlaying(!IsPlaying);

        public void SetPlaying(bool playing)
        {
            if (!IsReady || IsPlaying == playing)
                return;
            if (playing && playhead >= Duration)
                playhead = 0;
            IsPlaying = playing;
            UpdateAudio();
            Changed?.Invoke();
        }

        public void SetSound(bool enabled)
        {
            if (!IsReady || SoundEnabled == enabled)
                return;
            SoundEnabled = enabled;
            UpdateAudio();
            Changed?.Invoke();
        }

        public void Seek(float seconds)
        {
            if (!IsReady || !float.IsFinite(seconds))
                return;
            playhead = Mathf.Clamp(seconds, 0, Duration);
            DrawPose();
            UpdateAudio();
            Changed?.Invoke();
        }

        public void SetStyle(Style value)
        {
            if (value == CurrentStyle)
                return;
            CurrentStyle = value;
            DrawPose();
            Changed?.Invoke();
        }

        public void SetStrength(float value)
        {
            if (!float.IsFinite(value))
                return;
            value = Mathf.Clamp01(value);
            if (value.Equals(Strength))
                return;
            Strength = value;
            DrawPose();
            Changed?.Invoke();
        }

        public void SetScope(ArmScope value)
        {
            if (value == Scope)
                return;
            Scope = value;
            DrawPose();
            Changed?.Invoke();
        }

        public void SetView(View value)
        {
            if (value == CurrentView)
                return;
            CurrentView = value;
            UpdateViews();
            Changed?.Invoke();
        }

        private void Update()
        {
            if (!IsReady)
                return;
            if (renderWidth != Screen.width || renderHeight != Screen.height)
                UpdateViews();
            if (!IsPlaying)
                return;
            if (SoundEnabled && audioSource.isPlaying)
                playhead = (float)audioSource.timeSamples / audioSource.clip.frequency;
            else
                playhead = (playhead + Time.unscaledDeltaTime) % Duration;
            DrawPose();
        }

        private void UpdateAudio()
        {
            audioSource.Stop();
            if (!IsPlaying || !SoundEnabled)
                return;
            audioSource.timeSamples = Mathf.Clamp(Mathf.RoundToInt(playhead * audioSource.clip.frequency), 0, audioSource.clip.samples - 1);
            audioSource.Play();
        }

        public void SetControlsVisible(bool visible)
        {
            controlsVisible = visible;
            UpdateViews();
        }

        private void MeasureStage()
        {
            var positions = new Vector3[motion.Joints];
            var rotations = new Quaternion[motion.Joints];
            var low = new Vector3(float.MaxValue, float.MaxValue, float.MaxValue);
            var high = -low;
            var forward = Vector3.zero;
            for (var frame = 0; frame < motion.Frames; frame += 4)
            {
                BuildPose(motion.Source, frame, frame, 0, Style.Neutral, 0, ArmScope.Both, positions, rotations);
                forward += rotations[0] * Vector3.back;
                foreach (var position in positions)
                {
                    low = Vector3.Min(low, position);
                    high = Vector3.Max(high, position);
                }
            }
            stageHeight = Mathf.Max(high.y - low.y, 1f);
            stageRadius = Mathf.Max(high.x - low.x, high.z - low.z, stageHeight);
            groundCenter = new Vector3((low.x + high.x) * .5f, low.y, (low.z + high.z) * .5f);
            forward.y = 0;
            if (forward.sqrMagnitude > .01f)
                front = forward.normalized;
        }

        private Stage MakeStage(Camera camera, string name, int layer, float left, Color color)
        {
            // Equal perspective and scale on both sides keep the arm poses comparable.
            camera.rect = new Rect(left, 0, .5f, 1);
            camera.cullingMask = 1 | (1 << layer);
            camera.fieldOfView = 22f;
            camera.nearClipPlane = .1f;
            camera.farClipPlane = 1200f;
            camera.allowHDR = false;

            var holder = new GameObject(name).transform;
            holder.SetParent(transform, false);
            var material = new Material(ground.GetComponent<Renderer>().sharedMaterial) { color = color };
            var stage = new Stage(camera, material, motion.Joints);
            for (var joint = 1; joint < motion.Joints; joint++)
            {
                float length = motion.Offsets[joint].magnitude;
                if (length < .0001f)
                    continue;
                bool finger = motion.Groups[joint] is 1 or 2 && length < .09f;
                float width = finger ? .009f : .032f;
                stage.Bones[joint] = MakePart(holder, PrimitiveType.Cylinder, $"Bone {joint}", layer,
                    material, new Vector3(width, length * .5f, width));
                stage.Joints[joint] = MakePart(holder, PrimitiveType.Sphere, $"Joint {joint}", layer,
                    material, Vector3.one * (finger ? .01f : .047f));
            }
            stage.Joints[0] = MakePart(holder, PrimitiveType.Sphere, "Root", layer, material, Vector3.one * .047f);
            return stage;
        }

        private static Transform MakePart(Transform parent, PrimitiveType type, string name, int layer,
            Material material, Vector3 scale)
        {
            var part = GameObject.CreatePrimitive(type);
            Destroy(part.GetComponent<Collider>());
            part.name = name;
            part.layer = layer;
            part.transform.SetParent(parent, false);
            part.transform.localScale = scale;
            part.GetComponent<Renderer>().sharedMaterial = material;
            return part.transform;
        }

        private void UpdateViews()
        {
            if (originalStage == null || styledStage == null)
                return;
            renderWidth = Screen.width;
            renderHeight = Screen.height;
            var angle = CurrentView == View.Side ? 90f : CurrentView == View.ThreeQuarter ? 33f : 0f;
            var direction = (Quaternion.AngleAxis(angle, Vector3.up) * front + Vector3.up * .066f).normalized;
            ground.position = groundCenter - Vector3.up * .024f;
            // Cast both shadows away from the viewport split for every camera angle.
            sun.transform.rotation = Quaternion.LookRotation(-Vector3.ProjectOnPlane(direction, Vector3.up))
                * Quaternion.Euler(52f, -22f, 0);
            // The UI is scaled to a reference width of 1280 and occupies 104 units at the bottom.
            float aspect = renderWidth / (2f * Mathf.Max(1, renderHeight));
            float toolbar = controlsVisible ? Mathf.Min(.65f, aspect * 2f * 104f / 1280f) : 0;
            float size = Mathf.Max(stageHeight * .63f / (1 - toolbar), stageRadius * .62f / aspect);
            var target = groundCenter + Vector3.up * (stageHeight * .5f - size * toolbar);
            float distance = size / Mathf.Tan(.5f * originalStage.Camera.fieldOfView * Mathf.Deg2Rad);
            foreach (Camera camera in new[] { originalStage.Camera, styledStage.Camera })
            {
                camera.transform.position = target + direction * distance;
                camera.transform.LookAt(target, Vector3.up);
            }
        }

        private void DrawPose()
        {
            if (!IsReady || originalStage == null || styledStage == null)
                return;
            var frame = Mathf.Min(playhead * motion.Fps, motion.Frames - 1f);
            var first = Mathf.FloorToInt(frame);
            var second = Mathf.Min(first + 1, motion.Frames - 1);
            var fraction = frame - first;
            DrawStage(originalStage, motion.Source, first, second, fraction, Style.Neutral, 0);
            DrawStage(styledStage, motion.Reconstruction, first, second, fraction,
                ComparingEmotion || ComparingSeparated || ComparingLimb ? Style.Neutral : CurrentStyle, Strength);
        }

        private void DrawStage(Stage stage, Quaternion[] source, int first, int second, float fraction, Style style, float strength)
        {
            BuildPose(source, first, second, fraction, style, strength, Scope, stage.Positions, stage.Rotations);
            stage.Joints[0].position = stage.Positions[0];
            for (var joint = 1; joint < motion.Joints; joint++)
            {
                var bone = stage.Bones[joint];
                if (bone == null)
                    continue;
                Vector3 start = stage.Positions[motion.Parents[joint]];
                Vector3 end = stage.Positions[joint];
                bone.SetPositionAndRotation((start + end) * .5f, Quaternion.FromToRotation(Vector3.up, end - start));
                stage.Joints[joint].position = end;
            }
        }

        private void BuildPose(Quaternion[] source, int first, int second, float fraction, Style style, float strength, ArmScope scope,
            Vector3[] positions, Quaternion[] rotations)
        {
            for (var joint = 0; joint < motion.Joints; joint++)
            {
                var local = Quaternion.Slerp(source[first * motion.Joints + joint], source[second * motion.Joints + joint], fraction);
                local = ApplyStyle(motion, joint, local, style, strength, scope);
                var parent = motion.Parents[joint];
                if (parent < 0)
                {
                    positions[joint] = Vector3.Lerp(motion.Root[first], motion.Root[second], fraction) + motion.Offsets[joint];
                    rotations[joint] = local;
                }
                else
                {
                    positions[joint] = positions[parent] + rotations[parent] * motion.Offsets[joint];
                    rotations[joint] = rotations[parent] * local;
                }
            }
        }

        private static Quaternion ApplyStyle(MotionAsset data, int joint, Quaternion baseline, Style style, float strength, ArmScope scope)
        {
            var group = data.Groups[joint];
            if (style == Style.Neutral || strength <= 0 || !data.Eligible[joint] ||
                (scope == ArmScope.Left && group != 1) || (scope == ArmScope.Right && group != 2))
                return baseline;
            var gain = data.Gains[(style == Style.Expansive ? 0 : 2) + group - 1];
            var relative = baseline * Quaternion.Inverse(data.Centers[joint]);
            if (relative.w < 0)
                relative = new Quaternion(-relative.x, -relative.y, -relative.z, -relative.w);
            var axis = new Vector3(relative.x, relative.y, relative.z);
            var sine = axis.magnitude;
            if (sine < 1e-7f)
                return baseline;
            var angle = 2 * Mathf.Atan2(sine, relative.w) * Mathf.Rad2Deg;
            var maximum = data.Cap * strength;
            var correction = Mathf.Clamp(angle * strength * (gain - 1), -maximum, maximum);
            return Quaternion.AngleAxis(correction, axis / sine) * baseline;
        }

#if UNITY_EDITOR
        public void ValidateSpeech(TextAsset parity, TextAsset emotionParity, TextAsset separatedParity, TextAsset limbParity, string panelDirectory)
        {
            var generator = new SpeechGestures(Resources.Load<TextAsset>("gesture_library"));
            var silent = generator.Generate(new float[50], 300, out int silentCount);
            var signal = new float[50];
            signal[14] = 1;
            var first = generator.Generate(signal, 300, out int count);
            signal[14] = 0;
            signal[34] = 1;
            var shifted = generator.Generate(signal, 300, out int secondCount);
            if (silentCount != 0 || count != 1 || secondCount != 1)
                throw new InvalidDataException("Unexpected speech accent count.");
            float peak = 0;
            for (int frame = 0; frame < 300; frame++)
            {
                for (int joint = 0; joint < 75; joint++)
                {
                    int index = frame * 75 + joint;
                    if (!silent[index].Equals(silent[joint]) ||
                        ((joint == 0 || joint >= 63) && !first[index].Equals(silent[index])) ||
                        (frame >= 120 && !shifted[index].Equals(first[index - 120 * 75])))
                        throw new InvalidDataException("Silence, stance or shifted gesture timing failed.");
                    if (joint is 10 or 11 or 37 or 38)
                        peak = Mathf.Max(peak, AngularDistance(first[index], silent[index]));
                }
            }
            if (peak < 2)
                throw new InvalidDataException("A speech accent produced no visible arm movement.");
            Debug.Log($"Speech checks passed: silent rest, fixed lower body, 120-frame timing shift, peak arm change {peak:F1} degrees.");

            var demo = WavInput.Load(Path.Combine(Application.streamingAssetsPath, "Speech demo.wav"));
            try
            {
                int frames = Mathf.RoundToInt(demo.length * SpeechGestures.Fps);
                var track = generator.Generate(SpeechGestures.Envelope(demo), frames, out int gesturesMatched);
                if (frames != 1212 || gesturesMatched == 0)
                    throw new InvalidDataException("Expected the 20.2-second BEAT speech demo.");
                // Check two measured pauses in the bundled recording and the loop seam.
                foreach (int frame in new[] { 0, 102, 414, frames - 1 })
                    for (int joint = 0; joint < 75; joint++)
                        if (!track[frame * 75 + joint].Equals(silent[joint]))
                            throw new InvalidDataException($"Expected a resting pose at frame {frame}.");
                Debug.Log($"Speech demo passed: {gesturesMatched} strokes, rest at 1.7s and 6.9s, matching endpoints.");
                ValidateDirect(demo, frames, parity);
                var pair = new EmotionPair();
                pair.Verify(demo, emotionParity, separatedParity, limbParity);
                if (!String.IsNullOrEmpty(panelDirectory))
                    pair.WritePanel(panelDirectory);
            }
            finally { DestroyImmediate(demo); }
        }

        private static void ValidateDirect(AudioClip demo, int frames, TextAsset parity)
        {
            var network = new DirectSpeech(Resources.Load<TextAsset>("direct_speech"));
            var output = network.Generate(SpeechFeatures.Extract(demo), frames);
            var silence = network.Generate(new float[30, SpeechFeatures.Count], 120);
            if (parity == null)
                throw new InvalidDataException("Export the direct speech parity fixture before building.");
            using var reader = new BinaryReader(new MemoryStream(parity.bytes));
            if (reader.ReadUInt32() != 0x56505344)
                throw new InvalidDataException("Expected a DSPV parity fixture.");
            int checks = reader.ReadInt32();
            int count = reader.ReadInt32();
            if (checks < 1 || count != 16)
                throw new InvalidDataException("Invalid direct speech parity dimensions.");
            var indices = new int[count];
            for (int j = 0; j < count; j++)
                indices[j] = reader.ReadInt32();
            float maxError = 0;
            for (int i = 0; i < checks; i++)
            {
                int frame = reader.ReadInt32();
                foreach (int index in indices)
                    maxError = Mathf.Max(maxError, AngularDistance(output[frame * 75 + index], ReadRotation(reader)));
            }
            float maxAngle = 0;
            for (int i = 0; i < output.Length; i++)
            {
                int joint = i % 75;
                bool fixedJoint = Array.IndexOf(indices, joint) < 0;
                if ((fixedJoint || i < 75 || i >= output.Length - 75) && !output[i].Equals(silence[joint]))
                    throw new InvalidDataException("Direct speech changed the stance or loop seam.");
                if (i < silence.Length && !silence[i].Equals(silence[joint]))
                    throw new InvalidDataException("Silent speech input produced movement.");
                if (joint is 10 or 11 or 37 or 38)
                    maxAngle = Mathf.Max(maxAngle, AngularDistance(output[i], silence[joint]));
            }
            if (!float.IsFinite(maxError) || maxError > .05f || maxAngle < 2)
                throw new InvalidDataException($"Direct speech verification failed. Error {maxError:F5}, motion {maxAngle:F3} degrees.");
            Debug.Log($"Direct speech passed: {checks} frames x {count} joints, max Python error {maxError:F5} degrees, peak arm deviation {maxAngle:F2} degrees, silent rest and fixed stance.");
        }
#endif

        public bool ValidateSample(out string report)
        {
            try
            {
                var data = comparison ?? ReadMotion(Resources.Load<TextAsset>("motion"));
                var fixture = Resources.Load<TextAsset>("motion_parity");
                if (fixture == null)
                    throw new InvalidDataException("The motion parity fixture is missing.");
                using var reader = new BinaryReader(new MemoryStream(fixture.bytes));
                if (reader.ReadUInt32() != VerificationMagic)
                    throw new InvalidDataException("Unrecognized motion parity fixture.");
                var sampleCount = reader.ReadInt32();
                if (sampleCount < 1 || reader.ReadInt32() != data.Joints)
                    throw new InvalidDataException("The fixture and skeleton do not match.");
                var greatestError = 0f;
                var greatestControl = 0f;
                for (var sample = 0; sample < sampleCount; sample++)
                {
                    var frame = reader.ReadInt32();
                    if (frame < 0 || frame >= data.Frames)
                        throw new InvalidDataException("The fixture refers to a frame outside the clip.");
                    for (var joint = 0; joint < data.Joints; joint++)
                    {
                        var baseline = data.Reconstruction[frame * data.Joints + joint];
                        var expectedExpansive = ReadRotation(reader);
                        var expectedSubdued = ReadRotation(reader);
                        var expansive = ApplyStyle(data, joint, baseline, Style.Expansive, 1, ArmScope.Both);
                        var subdued = ApplyStyle(data, joint, baseline, Style.Subdued, 1, ArmScope.Both);
                        greatestError = Mathf.Max(greatestError, AngularDistance(expectedExpansive, expansive));
                        greatestError = Mathf.Max(greatestError, AngularDistance(expectedSubdued, subdued));
                        greatestControl = Mathf.Max(greatestControl, AngularDistance(baseline, expansive));
                        greatestControl = Mathf.Max(greatestControl, AngularDistance(baseline, subdued));
                        var zero = ApplyStyle(data, joint, baseline, Style.Subdued, 0, ArmScope.Both);
                        var neutral = ApplyStyle(data, joint, baseline, Style.Neutral, 1, ArmScope.Both);
                        var excluded = data.Groups[joint] == 1 ? ArmScope.Right : ArmScope.Left;
                        var otherArm = ApplyStyle(data, joint, baseline, Style.Expansive, 1, excluded);
                        if (!zero.Equals(baseline) || !neutral.Equals(baseline) || !otherArm.Equals(baseline) ||
                            (!data.Eligible[joint] && (!expansive.Equals(baseline) || !subdued.Equals(baseline))))
                            throw new InvalidDataException("An inactive joint moved.");
                    }
                }
                if (reader.BaseStream.Position != reader.BaseStream.Length)
                    throw new InvalidDataException("The motion fixture contains extra bytes.");
                report = FormattableString.Invariant($"{data.Frames} frames at {data.Fps:G} FPS; {sampleCount} parity samples; max endpoint error {greatestError:F4} degrees; max joint change {greatestControl:F4} degrees; neutral, zero strength, and excluded parts preserved exactly.");
                return greatestError <= VerificationTolerance && greatestControl <= data.Cap + .001f;
            }
            catch (Exception exception)
            {
                report = exception.Message;
                return false;
            }
        }

        private static float AngularDistance(Quaternion first, Quaternion second)
        {
            var relative = first * Quaternion.Inverse(second);
            var vectorLength = new Vector3(relative.x, relative.y, relative.z).magnitude;
            return 2f * Mathf.Atan2(vectorLength, Mathf.Abs(relative.w)) * Mathf.Rad2Deg;
        }

        private static MotionAsset ReadMotion(TextAsset asset)
        {
            if (asset == null)
                throw new InvalidDataException("The comparison motion is missing.");
            using var reader = new BinaryReader(new MemoryStream(asset.bytes));
            if (reader.ReadUInt32() != MotionMagic)
                throw new InvalidDataException("Unrecognized motion asset.");
            var frames = reader.ReadInt32();
            var joints = reader.ReadInt32();
            var fps = reader.ReadSingle();
            var cap = reader.ReadSingle();
            if (frames < 2 || frames > 100000 || joints != 75 || !float.IsFinite(fps) || fps <= 0 || !float.IsFinite(cap) || cap <= 0 || cap > 45)
                throw new InvalidDataException("Invalid motion shape or timing.");
            if (reader.BaseStream.Length != 20L + 34L * joints + 16L + frames * (12L + 32L * joints))
                throw new InvalidDataException("Motion size differs from its header.");
            var data = new MotionAsset(frames, joints, fps, cap);
            for (var joint = 0; joint < joints; joint++)
            {
                data.Parents[joint] = reader.ReadInt32();
                data.Groups[joint] = reader.ReadByte();
                var eligible = reader.ReadByte();
                data.Eligible[joint] = eligible == 1;
                data.Offsets[joint] = ReadVector(reader);
                data.Centers[joint] = ReadRotation(reader);
                var parent = data.Parents[joint];
                var group = data.Groups[joint];
                if ((joint == 0 ? parent != -1 : parent < 0 || parent >= joint) || group > 4 || eligible > 1 ||
                    (data.Eligible[joint] && group != 1 && group != 2))
                    throw new InvalidDataException("Invalid skeleton or part metadata.");
            }
            for (var style = 0; style < data.Gains.Length; style++)
            {
                var gain = reader.ReadSingle();
                if (!float.IsFinite(gain) || gain < .5f || gain > 1.5f)
                    throw new InvalidDataException("Invalid arm style gain.");
                data.Gains[style] = gain;
            }
            for (var frame = 0; frame < frames; frame++)
            {
                data.Root[frame] = ReadVector(reader);
                for (var joint = 0; joint < joints; joint++)
                {
                    var index = frame * joints + joint;
                    data.Source[index] = ReadRotation(reader);
                    data.Reconstruction[index] = ReadRotation(reader);
                }
            }
            return data;
        }

        private static Vector3 ReadVector(BinaryReader reader)
        {
            var x = reader.ReadSingle();
            var y = reader.ReadSingle();
            var z = reader.ReadSingle();
            if (!float.IsFinite(x) || !float.IsFinite(y) || !float.IsFinite(z))
                throw new InvalidDataException("Motion vectors must be finite.");
            return new Vector3(x, y, z);
        }

        internal static Quaternion ReadRotation(BinaryReader reader)
        {
            var xyz = ReadVector(reader);
            var w = reader.ReadSingle();
            var normSquared = xyz.sqrMagnitude + w * w;
            if (!float.IsFinite(normSquared) || Mathf.Abs(normSquared - 1) > .001f)
                throw new InvalidDataException("Motion rotations must be normalized quaternions.");
            return new Quaternion(xyz.x, xyz.y, xyz.z, w).normalized;
        }

        private void OnDestroy()
        {
            if (IsSpeech && audioSource != null)
                Destroy(audioSource.clip);
            if (originalStage != null)
                Destroy(originalStage.Material);
            if (styledStage != null)
                Destroy(styledStage.Material);
        }

        private sealed class MotionAsset
        {
            public readonly int Frames, Joints;
            public readonly float Fps, Cap;
            public readonly int[] Parents;
            public readonly byte[] Groups;
            public readonly bool[] Eligible;
            public readonly Vector3[] Offsets, Root;
            public readonly Quaternion[] Centers, Source, Reconstruction;
            public readonly float[] Gains = new float[4];

            public MotionAsset(MotionAsset rig, Quaternion[] poses, int frames, Quaternion[] other = null)
            {
                Frames = frames;
                Joints = rig.Joints;
                Fps = SpeechGestures.Fps;
                Cap = rig.Cap;
                Parents = rig.Parents;
                Groups = rig.Groups;
                Eligible = rig.Eligible;
                Offsets = rig.Offsets;
                Gains = rig.Gains;
                Root = new Vector3[frames];
                Source = poses;
                Reconstruction = other ?? poses;
                Centers = new Quaternion[Joints];
                if (other != null)
                    return; // Neither generated track uses the fitted arm-style transform.
                for (int joint = 0; joint < Joints; joint++)
                {
                    if (!Eligible[joint])
                        continue;
                    // Average and orthogonalize the first two rotation rows as
                    // in the original 6D style fit. Inverse rotates axes to rows.
                    Vector3 x = Vector3.zero, y = Vector3.zero;
                    for (int frame = 0; frame < frames; frame++)
                    {
                        var inverse = Quaternion.Inverse(poses[frame * Joints + joint]);
                        x += inverse * Vector3.right;
                        y += inverse * Vector3.up;
                    }
                    Vector3.OrthoNormalize(ref x, ref y);
                    Centers[joint] = Quaternion.Inverse(Quaternion.LookRotation(Vector3.Cross(x, y), y));
                }
            }

            public MotionAsset(int frames, int joints, float fps, float cap)
            {
                Frames = frames;
                Joints = joints;
                Fps = fps;
                Cap = cap;
                Parents = new int[joints];
                Groups = new byte[joints];
                Eligible = new bool[joints];
                Offsets = new Vector3[joints];
                Root = new Vector3[frames];
                Centers = new Quaternion[joints];
                Source = new Quaternion[frames * joints];
                Reconstruction = new Quaternion[frames * joints];
            }
        }

        private sealed class Stage
        {
            public readonly Camera Camera;
            public readonly Material Material;
            public readonly Transform[] Bones, Joints;
            public readonly Vector3[] Positions;
            public readonly Quaternion[] Rotations;

            public Stage(Camera camera, Material material, int count)
            {
                Camera = camera;
                Material = material;
                Bones = new Transform[count];
                Joints = new Transform[count];
                Positions = new Vector3[count];
                Rotations = new Quaternion[count];
            }
        }
    }
}
