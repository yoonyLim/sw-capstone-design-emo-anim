using System;
using System.Collections;
using System.IO;
using System.Linq;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.UIElements;

namespace EmoAnimLab
{
    [RequireComponent(typeof(UIDocument), typeof(MotionComparison))]
    public sealed class LabInterface : MonoBehaviour
    {
        private MotionComparison motion;
        private VisualElement root;
        private Label strengthValue;
        private Label playbackTime;
        private VisualElement panel;
        private Button playback;
        private Button sound;
        private Slider timeline;
        private Label status;
        private string activeInput = "comparison";
        private static readonly EmotionInput[] Conditions = (EmotionInput[])Enum.GetValues(typeof(EmotionInput));
        private static string DemoPath => Path.Combine(Application.streamingAssetsPath, "Speech demo.wav");

        private void Start()
        {
            root = GetComponent<UIDocument>().rootVisualElement;
            motion = GetComponent<MotionComparison>();
            motion.Initialize();
            if (!motion.IsReady)
            {
                root.Q<Label>("status").text = "Motion could not load. Check the Unity Console.";
                root.Q<VisualElement>("controls").SetEnabled(false);
                return;
            }

            strengthValue = root.Q<Label>("strength-value");
            playbackTime = root.Q<Label>("playback-time");
            panel = root.Q("interface");
            playback = root.Q<Button>("playback");
            sound = root.Q<Button>("sound");
            timeline = root.Q<Slider>("timeline");
            status = root.Q<Label>("status");
            status.enableRichText = false;
            timeline.highValue = motion.Duration;
            timeline.RegisterValueChangedCallback(change => motion.Seek(change.newValue));
            Slider strength = root.Q<Slider>("strength");
            strength.SetValueWithoutNotify(motion.Strength);
            strength.RegisterValueChangedCallback(change => motion.SetStrength(change.newValue));

            Bind("toggle-ui", ToggleUI);
            Bind("neutral", () => motion.SetStyle(MotionComparison.Style.Neutral));
            Bind("expansive", () => motion.SetStyle(MotionComparison.Style.Expansive));
            Bind("subdued", () => motion.SetStyle(MotionComparison.Style.Subdued));
            Bind("both", () => motion.SetScope(MotionComparison.ArmScope.Both));
            Bind("left", () => motion.SetScope(MotionComparison.ArmScope.Left));
            Bind("right", () => motion.SetScope(MotionComparison.ArmScope.Right));
            Bind("front", () => motion.SetView(MotionComparison.View.Front));
            Bind("side", () => motion.SetView(MotionComparison.View.Side));
            Bind("three-quarter", () => motion.SetView(MotionComparison.View.ThreeQuarter));
            Bind("playback", () => motion.TogglePlaying());
            Bind("restart", () => motion.Seek(0));
            Bind("sound", () => motion.SetSound(!motion.SoundEnabled));
            Bind("open-wav", () => OpenSpeech(null));
            Bind("speech-demo", () => OpenSpeech(DemoPath));
            Bind("emotion", () => SelectMode(MotionComparison.SpeechMode.Emotion));
            Bind("limb", () => SelectMode(MotionComparison.SpeechMode.Limb));
            Bind("separated", () => SelectMode(MotionComparison.SpeechMode.Separated));
            Bind("baseline", () => motion.ToggleBaseline());
            Bind("direct", () => SelectMode(MotionComparison.SpeechMode.Direct));
            Bind("retrieval", () => SelectMode(MotionComparison.SpeechMode.Clips));
            foreach (var entry in Conditions)
                Bind("condition-" + entry, () => { motion.SetCondition(entry); SpeechStatus(); });
            Bind("comparison", () =>
            {
                activeInput = "comparison";
                motion.ShowComparison();
                ShowStatus("Recorded motion and five-part reconstruction");
            });
            motion.Changed += SyncControls;
            SyncControls();
            var args = Environment.GetCommandLineArgs();
            string path = args.SkipWhile(arg => arg != "-labWav").Skip(1).FirstOrDefault();
            OpenSpeech(path ?? DemoPath);
            if (motion.IsSpeech)
                ToggleUI();
            string capture = args.SkipWhile(arg => arg != "-labSmoke").Skip(1).FirstOrDefault();
            string film = args.SkipWhile(arg => arg != "-labFilm").Skip(1).FirstOrDefault();
            if (!String.IsNullOrEmpty(film))
                StartCoroutine(RecordComparison(film));
            else if (!String.IsNullOrEmpty(capture))
                StartCoroutine(Smoke(capture));
        }

        private void ShowStatus(string message, bool error = false)
        {
            status.text = message;
            status.tooltip = message;
            status.EnableInClassList("error", error);
            if (error && panel.ClassListContains("hidden"))
                ToggleUI();
        }

        private void OpenSpeech(string path)
        {
            bool resume = motion.IsPlaying;
            motion.SetPlaying(false);
            try
            {
                path ??= WavInput.PickFile();
                if (string.IsNullOrEmpty(path))
                {
                    motion.SetPlaying(resume);
                    return;
                }
                motion.OpenSpeech(path);
                activeInput = path == DemoPath ? "speech-demo" : "open-wav";
                SpeechStatus();
                SyncControls();
            }
            catch (Exception exception)
            {
                motion.SetPlaying(resume);
                ShowStatus($"Could not open WAV. {exception.Message}", true);
                Debug.LogWarning(exception.Message);
            }
        }

        private void SelectMode(MotionComparison.SpeechMode mode)
        {
            try
            {
                motion.SetSpeechMode(mode);
                SpeechStatus();
            }
            catch (Exception exception)
            {
                ShowStatus(exception.Message, true);
                Debug.LogWarning(exception.Message);
            }
        }

        private void SpeechStatus()
        {
            if ((motion.ComparingLimb || motion.ComparingSeparated) && motion.SpeechLevels.Max() > 0)
            {
                ShowStatus(motion.ClipName);
                return;
            }
            string message = motion.ComparingEmotion
                ? (motion.Condition == EmotionInput.Automatic ? "Inferred vector" : "Manual label")
                : motion.UseDirect ? "Audio to joint rotations"
                : $"{motion.StrokeCount} matched gestures";
            if (motion.SpeechLevels.Max() == 0)
                message = "Silent track. Holding rest pose.";
            ShowStatus($"{motion.ClipName}   /   {message}");
        }

        private void ToggleUI()
        {
            bool hidden = !panel.ClassListContains("hidden");
            panel.EnableInClassList("hidden", hidden);
            motion.SetControlsVisible(!hidden);
        }

        // Exercise the runtime button bindings even when the smoke player has no keyboard focus.
        private void Submit(string name)
        {
            var button = root.Q<Button>(name);
            using var submit = NavigationSubmitEvent.GetPooled();
            submit.target = button;
            button.SendEvent(submit);
        }

        // Deterministic capture at the shared playhead. The WAV is muxed separately.
        private IEnumerator RecordComparison(string directory)
        {
            if ((!motion.ComparingLimb && !motion.ComparingSeparated) || Directory.Exists(directory))
            {
                Debug.LogError("Film requires a valid WAV and a new output folder.");
                Application.Quit(1);
                yield break;
            }
            Directory.CreateDirectory(directory);
            motion.SetView(MotionComparison.View.ThreeQuarter);
            int count = (motion.FrameCount + 1) / 2;
            for (int i = 0; i < count; ++i)
            {
                motion.Seek(i / 30f);
                yield return new WaitForEndOfFrame();
                var frame = ScreenCapture.CaptureScreenshotAsTexture();
                File.WriteAllBytes(Path.Combine(directory, $"{i:D5}.jpg"), frame.EncodeToJPG(96));
                Destroy(frame);
            }
            Debug.Log($"Paired capture complete, {count} frames at 30 Hz.");
            Application.Quit();
        }

        private IEnumerator Smoke(string capture)
        {
            yield return new WaitForEndOfFrame();
            if (panel.resolvedStyle.display != DisplayStyle.None || !motion.ComparingLimb || !motion.SoundEnabled ||
                !root.Q<Button>("limb").ClassListContains("selected") ||
                !Mathf.Approximately(timeline.highValue, motion.Duration))
            {
                Debug.LogError("Speech track or transport failed to load");
                Application.Quit(1);
                yield break;
            }
            float start = motion.Duration * .3f;
            motion.Seek(start);
            var source = GetComponent<AudioSource>();
            source.volume = 0;
            motion.SetPlaying(true);
            yield return new WaitForSecondsRealtime(.45f);
            float drift = Mathf.Abs(motion.CurrentTime - (float)source.timeSamples / source.clip.frequency);
            if (!source.isPlaying || motion.CurrentTime <= start || drift > .1f)
            {
                Debug.LogError($"Audio transport failed. Playing={source.isPlaying}, drift={drift:F3}s, playhead={motion.CurrentTime:F3}s");
                Application.Quit(1);
                yield break;
            }
            motion.SetPlaying(false);
            ToggleUI();
            motion.Seek(motion.Duration * .8f);
            motion.SetView(MotionComparison.View.ThreeQuarter);
            yield return new WaitForEndOfFrame();
            ScreenCapture.CaptureScreenshot(capture);
            Debug.Log($"Paired playback passed: {motion.ClipName}, {motion.FrameCount} frames, playhead drift {drift:F3}s.");
            yield return new WaitForSecondsRealtime(.4f);
            float paused = motion.CurrentTime;
            Submit("toggle-ui");
            yield return new WaitForEndOfFrame();
            if (panel.resolvedStyle.display != DisplayStyle.None || motion.CurrentTime != paused)
            {
                Debug.LogError("Hiding controls failed");
                Application.Quit(1);
                yield break;
            }
            string clean = Path.Combine(Path.GetDirectoryName(capture), Path.GetFileNameWithoutExtension(capture) + "_clean.png");
            ScreenCapture.CaptureScreenshot(clean);
            yield return new WaitForSecondsRealtime(.4f);
            ToggleUI();
            yield return new WaitForEndOfFrame();
            if (panel.resolvedStyle.display == DisplayStyle.None || motion.CurrentTime != paused)
            {
                Debug.LogError("Restoring controls failed");
                Application.Quit(1);
                yield break;
            }
            Debug.Log("Hide and restore controls passed");
            Submit("emotion");
            yield return new WaitForEndOfFrame();
            if (!motion.ComparingEmotion || !root.Q<Button>("condition-Automatic").ClassListContains("selected") ||
                motion.CurrentTime != paused)
            {
                Debug.LogError("Emotion comparison failed");
                Application.Quit(1);
                yield break;
            }
            Submit("baseline");
            yield return new WaitForEndOfFrame();
            if (!motion.OriginalBaseline || motion.CurrentTime != paused || motion.Condition != EmotionInput.Automatic)
            {
                Debug.LogError("Original Direct baseline selection failed");
                Application.Quit(1);
                yield break;
            }
            string original = Path.Combine(Path.GetDirectoryName(capture), Path.GetFileNameWithoutExtension(capture) + "_original.png");
            ScreenCapture.CaptureScreenshot(original);
            yield return new WaitForSecondsRealtime(.3f);
            Submit("baseline");
            if (motion.OriginalBaseline || motion.CurrentTime != paused)
            {
                Debug.LogError("Matched baseline selection failed");
                Application.Quit(1);
                yield break;
            }
            Debug.Log("Original Direct and matched baseline switch passed");
            foreach (var entry in Conditions)
            {
                Submit("condition-" + entry);
                if (motion.Condition != entry || motion.CurrentTime != paused ||
                    !root.Q<Button>("condition-" + entry).ClassListContains("selected"))
                {
                    Debug.LogError("Condition failed: " + entry);
                    Application.Quit(1);
                    yield break;
                }
            }
            Submit("condition-Automatic");
            Debug.Log("Manual labels and automatic selection passed");
            Submit("retrieval");
            if (motion.UseDirect || motion.StrokeCount == 0 || motion.CurrentTime != paused ||
                !root.Q<Button>("retrieval").ClassListContains("selected"))
            {
                Debug.LogError("Clip matching mode failed");
                Application.Quit(1);
                yield break;
            }
            Submit("direct");
            if (!motion.UseDirect || motion.CurrentTime != paused || !root.Q<Button>("direct").ClassListContains("selected"))
            {
                Debug.LogError("Returning to direct generation failed");
                Application.Quit(1);
                yield break;
            }
            Debug.Log("Direct and clip matching switch passed");
            Submit("emotion");
            if (!motion.ComparingEmotion || motion.Condition != EmotionInput.Automatic || motion.CurrentTime != paused)
            {
                Debug.LogError("Returning to paired generation failed");
                Application.Quit(1);
                yield break;
            }
            Submit("separated");
            if (!motion.ComparingSeparated || motion.CurrentTime != paused ||
                !root.Q("manual-style").ClassListContains("hidden") || !root.Q("conditions").ClassListContains("hidden"))
            {
                Debug.LogError("Could not switch back to separated playback");
                Application.Quit(1);
                yield break;
            }
            Debug.Log("Separated comparison and shared playhead passed");
            Submit("limb");
            if (!motion.ComparingLimb || motion.CurrentTime != paused ||
                !root.Q("manual-style").ClassListContains("hidden") || !root.Q("conditions").ClassListContains("hidden"))
            {
                Debug.LogError("Could not restore limb playback");
                Application.Quit(1);
                yield break;
            }
            Debug.Log("Limb comparison and shared playhead passed");
            Submit("comparison");
            var strength = root.Q<Slider>("strength");
            strength.value = 0.55f;
            timeline.value = 8f;
            Submit("left");
            Submit("side");
            Submit("subdued");
            if (motion.IsSpeech || !root.Q<Button>("comparison").ClassListContains("selected") ||
                Mathf.Abs(motion.Strength - .55f) > .001f || Mathf.Abs(motion.CurrentTime - 8f) > .001f ||
                !root.Q<Button>("subdued").ClassListContains("selected") || !root.Q<Button>("left").ClassListContains("selected") ||
                !root.Q<Button>("side").ClassListContains("selected"))
            {
                Debug.LogError("Gesture Style Lab controls did not update runtime state");
                Application.Quit(1);
                yield break;
            }
            Submit("playback");
            yield return new WaitForSecondsRealtime(.3f);
            Submit("playback");
            if (motion.CurrentTime <= 8f || playback.text != "Play" || motion.SoundEnabled)
            {
                Debug.LogError("Gesture Style Lab transport did not advance or pause correctly");
                Application.Quit(1);
                yield break;
            }
            Submit("neutral");
            Submit("both");
            Submit("three-quarter");
            timeline.value = 8f;
            if (motion.CurrentStyle != MotionComparison.Style.Neutral || strength.enabledSelf ||
                motion.Scope != MotionComparison.ArmScope.Both || motion.CurrentView != MotionComparison.View.ThreeQuarter)
            {
                Debug.LogError("Unstyled reconstruction failed");
                Application.Quit(1);
                yield break;
            }
            Debug.Log("Reconstruction controls passed: left arm, subdued at 55%, side view, timeline, play/pause and neutral reset.");
            yield return new WaitForEndOfFrame();
            string reconstruction = Path.Combine(Path.GetDirectoryName(capture),
                Path.GetFileNameWithoutExtension(capture) + "_reconstruction.png");
            ScreenCapture.CaptureScreenshot(reconstruction);
            yield return new WaitForSecondsRealtime(.4f);
            Debug.Log("Gesture Style Lab player smoke passed");
            Application.Quit();
        }

        private void Bind(string name, Action activate) => root.Q<Button>(name).clicked += activate;

        private void Mark(string name, bool selected) => root.Q<Button>(name).EnableInClassList("selected", selected);

        private void SyncControls()
        {
            Mark("comparison", activeInput == "comparison");
            bool paired = motion.ComparingEmotion;
            bool separated = motion.ComparingSeparated;
            bool limb = motion.ComparingLimb;
            Mark("limb", limb);
            root.Q<Button>("limb").SetEnabled(motion.IsSpeech);
            Mark("separated", separated);
            root.Q<Button>("separated").SetEnabled(motion.IsSpeech);
            root.Q("separated-info").EnableInClassList("hidden", !separated && !limb);
            Mark("emotion", paired);
            var baseline = root.Q<Button>("baseline");
            baseline.EnableInClassList("hidden", !paired);
            baseline.text = motion.OriginalBaseline ? "Use matched" : "Use original";
            root.Q<Button>("emotion").SetEnabled(motion.IsSpeech);
            root.Q("conditions").EnableInClassList("hidden", !paired);
            root.Q("manual-style").EnableInClassList("hidden", paired || separated || limb);
            foreach (var entry in Conditions)
                Mark("condition-" + entry, paired && motion.Condition == entry);
            Mark("direct", motion.IsSpeech && motion.UseDirect);
            Mark("retrieval", motion.IsSpeech && motion.Mode == MotionComparison.SpeechMode.Clips);
            root.Q<Button>("direct").SetEnabled(motion.IsSpeech);
            root.Q<Button>("retrieval").SetEnabled(motion.IsSpeech);
            Mark("speech-demo", activeInput == "speech-demo");
            Mark("open-wav", activeInput == "open-wav");
            timeline.SetValueWithoutNotify(motion.CurrentTime);
            timeline.highValue = motion.Duration;
            root.Q<Label>("source-caption").text = limb ? "Separated (single gain)" : separated ? "Previous Automatic" : paired
                ? (motion.OriginalBaseline ? "Original Direct" : "Audio only (matched)")
                : motion.IsSpeech ? "Base motion" : "Original motion";
            string style = motion.CurrentStyle.ToString();
            root.Q<Label>("preview-caption").text = limb ? "Five-part Autoencoder (limb-specific)" : separated ? "Separated timing, activity and emotion" : paired
                ? (motion.Condition == EmotionInput.Automatic ? "Audio + inferred emotion vector" : $"Audio + {motion.Condition} (manual label)")
                : motion.IsSpeech ? style : $"Reconstruction ({style})";
            Mark("neutral", motion.CurrentStyle == MotionComparison.Style.Neutral);
            Mark("expansive", motion.CurrentStyle == MotionComparison.Style.Expansive);
            Mark("subdued", motion.CurrentStyle == MotionComparison.Style.Subdued);
            Mark("both", motion.Scope == MotionComparison.ArmScope.Both);
            Mark("left", motion.Scope == MotionComparison.ArmScope.Left);
            Mark("right", motion.Scope == MotionComparison.ArmScope.Right);
            Mark("front", motion.CurrentView == MotionComparison.View.Front);
            Mark("side", motion.CurrentView == MotionComparison.View.Side);
            Mark("three-quarter", motion.CurrentView == MotionComparison.View.ThreeQuarter);
            strengthValue.text = $"{Mathf.RoundToInt(motion.Strength * 100)}%";
            Slider strength = root.Q<Slider>("strength");
            strength.SetEnabled(motion.CurrentStyle != MotionComparison.Style.Neutral);
            playback.text = motion.IsPlaying ? "Pause" : "Play";
            sound.text = motion.SoundEnabled ? "Audio on" : "Muted";
            Mark("sound", motion.SoundEnabled);
            SyncTime();
        }

        private void Update()
        {
            if (timeline == null)
                return;
            var keyboard = Keyboard.current;
            if (keyboard != null && keyboard.hKey.wasPressedThisFrame)
                ToggleUI();
            if (panel.ClassListContains("hidden") && keyboard != null)
            {
                if (keyboard.spaceKey.wasPressedThisFrame)
                    motion.TogglePlaying();
                if (keyboard.oKey.wasPressedThisFrame)
                    OpenSpeech(null);
            }
            SyncTime();
        }

        private void SyncTime()
        {
            timeline.SetValueWithoutNotify(motion.CurrentTime);
            playbackTime.text = $"{FormatTime(motion.CurrentTime)} / {FormatTime(motion.Duration)}";
        }

        private static string FormatTime(float seconds)
        {
            int tenths = Mathf.FloorToInt(seconds * 10);
            return $"{tenths / 600:00}:{tenths % 600 / 10:00}.{tenths % 10}";
        }

        private void OnDestroy()
        {
            if (motion != null)
                motion.Changed -= SyncControls;
        }
    }
}
