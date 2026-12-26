using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.UIElements;

namespace EmoAnimLab
{
    public static class LabBuild
    {
        public const string ScenePath = "Assets/Scenes/GestureStyleLab.unity";
        private const string PanelPath = "Assets/UI/LabPanel.asset";

        public static void CreateScene()
        {
            Directory.CreateDirectory("Assets/Scenes");
            PanelSettings panel = AssetDatabase.LoadAssetAtPath<PanelSettings>(PanelPath);
            if (panel == null)
            {
                panel = ScriptableObject.CreateInstance<PanelSettings>();
                AssetDatabase.CreateAsset(panel, PanelPath);
            }
            panel.scaleMode = PanelScaleMode.ScaleWithScreenSize;
            panel.referenceResolution = new Vector2Int(1280, 760);
            panel.screenMatchMode = PanelScreenMatchMode.MatchWidthOrHeight;
            panel.match = 0f;
            panel.clearColor = false;
            panel.themeStyleSheet = AssetDatabase.LoadAssetAtPath<ThemeStyleSheet>("Assets/UI/LabTheme.tss");
            if (panel.themeStyleSheet == null)
                throw new InvalidOperationException("Runtime UI theme did not import");
            EditorUtility.SetDirty(panel);

            var scene = EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);
            var ground = GameObject.CreatePrimitive(PrimitiveType.Plane);
            ground.transform.localScale = new Vector3(140f, 1f, 140f);
            var host = new GameObject("Motion comparison");
            host.SetActive(false);
            var motion = host.AddComponent<MotionComparison>();
            motion.ground = ground.transform;
            motion.sourceCamera = Camera.main;
            motion.sun = UnityEngine.Object.FindAnyObjectByType<Light>();
            var doc = host.AddComponent<UIDocument>();
            doc.panelSettings = panel;
            doc.visualTreeAsset = AssetDatabase.LoadAssetAtPath<VisualTreeAsset>("Assets/UI/Lab.uxml");
            if (doc.visualTreeAsset == null)
                throw new InvalidOperationException("Prototype UI did not import");
            host.AddComponent<LabInterface>();
            host.SetActive(true);

            var contents = doc.visualTreeAsset.CloneTree();
            if (contents.Q<Slider>("strength") == null || contents.Q<Button>("subdued") == null || contents.Q<Slider>("timeline") == null ||
                contents.Q<Button>("open-wav") == null || contents.Q<Button>("speech-demo") == null ||
                contents.Q<Button>("direct") == null || contents.Q<Button>("retrieval") == null ||
                contents.Q<Button>("emotion") == null || contents.Q<Button>("condition-Automatic") == null ||
                contents.Q<Button>("separated") == null ||
                contents.Q<Button>("toggle-ui") == null || contents.Q<Button>("comparison") == null)
                throw new InvalidOperationException("Prototype controls missing after UXML import");

            EditorSceneManager.SaveScene(scene, ScenePath);
            EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(ScenePath, true) };
            PlayerSettings.productName = "Gesture Style Lab";
            PlayerSettings.defaultScreenWidth = 1280;
            PlayerSettings.defaultScreenHeight = 760;
            PlayerSettings.fullScreenMode = FullScreenMode.Windowed;
            PlayerSettings.resizableWindow = true;
            AssetDatabase.SaveAssets();
            Debug.Log("Gesture Style Lab scene created");
        }

        public static void VerifyAndBuild()
        {
            CreateScene();
            var game = new GameObject("Parity check");
            try
            {
                var motion = game.AddComponent<MotionComparison>();
                if (!motion.ValidateSample(out string result))
                    throw new InvalidOperationException(result);
                Debug.Log(result);
                string panel = Environment.GetCommandLineArgs().SkipWhile(a => a != "-labPanel").Skip(1).FirstOrDefault();
                motion.ValidateSpeech(AssetDatabase.LoadAssetAtPath<TextAsset>("Assets/Editor/direct_parity.bytes"),
                    AssetDatabase.LoadAssetAtPath<TextAsset>("Assets/Editor/emotion_parity.bytes"),
                    AssetDatabase.LoadAssetAtPath<TextAsset>("Assets/Editor/separated_parity.bytes"),
                    AssetDatabase.LoadAssetAtPath<TextAsset>("Assets/Editor/limb_specific_parity.bytes"), panel);
            }
            finally { UnityEngine.Object.DestroyImmediate(game); }
            string[] args = Environment.GetCommandLineArgs();
            string output = args.SkipWhile(arg => arg != "-labOutput").Skip(1).FirstOrDefault();
            if (String.IsNullOrEmpty(output))
                return;
            Directory.CreateDirectory(Path.GetDirectoryName(output));
            var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions
            {
                scenes = new[] { ScenePath },
                locationPathName = output,
                target = BuildTarget.StandaloneWindows64,
                options = BuildOptions.None,
            });
            if (report.summary.result != BuildResult.Succeeded)
                throw new InvalidOperationException($"Windows build failed: {report.summary.result}, {report.summary.totalErrors} errors");
            Debug.Log($"Gesture Style Lab Windows build succeeded: {output}");
        }
    }
}
