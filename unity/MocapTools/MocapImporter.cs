// Лежит в папке MocapTools (её целиком в Assets).
// Каждый FBX из мокапа (имя *_humanoid.fbx или папка Mocap) импортируется сам:
//   Humanoid со своим скелетом, челюсть привязана, клип без зацикливания, поворот и высота как в съёмке.
using System.Linq;
using UnityEditor;
using UnityEngine;

public class MocapImporter : AssetPostprocessor
{
    static bool IsProps(string path) =>
        System.IO.Path.GetFileName(path).StartsWith("props", System.StringComparison.OrdinalIgnoreCase) &&
        path.EndsWith(".fbx", System.StringComparison.OrdinalIgnoreCase);

    static bool IsMocap(string path) =>
        !IsProps(path) && (path.EndsWith("_humanoid.fbx", System.StringComparison.OrdinalIgnoreCase) ||
        path.Replace('\\', '/').Contains("/Mocap/"));

    void OnPreprocessModel()
    {
        if (IsProps(assetPath))
        {   // предметы (оружие по меткам): обычная анимация пустышек Prop_N, без зацикливания и сжатия
            var p = (ModelImporter)assetImporter;
            p.animationType = ModelImporterAnimationType.Generic;
            p.importAnimation = true;
            p.animationCompression = ModelImporterAnimationCompression.Off;
            return;
        }
        if (!IsMocap(assetPath)) return;
        var imp = (ModelImporter)assetImporter;
        if (imp.animationType != ModelImporterAnimationType.Human)
        {
            imp.animationType = ModelImporterAnimationType.Human;
            imp.avatarSetup = ModelImporterAvatarSetup.CreateFromThisModel;
        }
        imp.importAnimation = true;
        imp.resampleCurves = false;
        imp.animationCompression = ModelImporterAnimationCompression.Off; // мокап: не терять мелкие движения
    }

    void OnPreprocessAnimation()
    {
        if (!IsMocap(assetPath) && !IsProps(assetPath)) return;
        var imp = (ModelImporter)assetImporter;
        // весь дубль — первым (для кат-сцены); куски из clips.json (нарезка в «Просмотр и правка») — после него
        var clips = imp.defaultClipAnimations.Take(1).ToArray();
        foreach (var c in clips)
        {
            c.loopTime = false;
            c.keepOriginalOrientation = true;
            c.keepOriginalPositionY = true;
            c.keepOriginalPositionXZ = true;
            c.lockRootRotation = false;
            c.lockRootHeightY = false;
            c.lockRootPositionXZ = false;
        }
        if (IsMocap(assetPath) && clips.Length > 0)
            clips = clips.Concat(GameClips(assetPath, clips[0])).ToArray();
        imp.clipAnimations = clips;
    }

    [System.Serializable] class JClip { public string name; public int first; public int last; public bool loop; }
    [System.Serializable] class JFile { public string file; public JClip[] clips; }
    [System.Serializable] class JRoot { public float fps; public JFile[] files; }

    static ModelImporterClipAnimation[] GameClips(string fbxPath, ModelImporterClipAnimation whole)
    {
        string json = System.IO.Path.Combine(System.IO.Path.GetDirectoryName(fbxPath), "clips.json");
        if (!System.IO.File.Exists(json)) return new ModelImporterClipAnimation[0];
        var root = JsonUtility.FromJson<JRoot>(System.IO.File.ReadAllText(json));
        string me = System.IO.Path.GetFileNameWithoutExtension(fbxPath);
        var f = root?.files?.FirstOrDefault(x => x.file == me);
        if (f?.clips == null) return new ModelImporterClipAnimation[0];
        return f.clips.Select(c => new ModelImporterClipAnimation
        {
            name = c.name,
            takeName = whole.takeName,
            firstFrame = c.first,
            lastFrame = c.last,
            loopTime = c.loop,
            loopPose = c.loop,                  // петля: Unity сводит конец с началом — без рывка
            // игровой кусок: начинается в нуле, лицом вперёд, высота по стопам
            keepOriginalOrientation = false,
            keepOriginalPositionXZ = false,
            keepOriginalPositionY = false,
            heightFromFeet = true,
            lockRootRotation = c.loop,          // стойка на месте не уплывает и не разворачивается
            lockRootPositionXZ = c.loop,
            lockRootHeightY = true,
        }).ToArray();
    }

    // поменяли нарезку — пересобрать FBX в той же папке
    static void OnPostprocessAllAssets(string[] imported, string[] deleted, string[] moved, string[] movedFrom)
    {
        foreach (var j in imported.Where(p => System.IO.Path.GetFileName(p) == "clips.json"))
        {
            string dir = System.IO.Path.GetDirectoryName(j).Replace('\\', '/');
            foreach (var fbx in AssetDatabase.FindAssets("t:Model", new[] { dir }).Select(AssetDatabase.GUIDToAssetPath)
                         .Where(p => p.EndsWith("_humanoid.fbx", System.StringComparison.OrdinalIgnoreCase)))
                AssetDatabase.ImportAsset(fbx, ImportAssetOptions.ForceUpdate);
        }
    }

    void OnPostprocessModel(GameObject root)
    {
        if (!IsMocap(assetPath)) return;
        var imp = (ModelImporter)assetImporter;
        var hd = imp.humanDescription;
        if (hd.human == null || hd.human.Length == 0 || hd.human.Any(h => h.humanName == "Jaw")) return;
        if (root.GetComponentsInChildren<Transform>().All(t => t.name != "Jaw")) return;
        // автопривязка Unity пропускает челюсть — добавляем и импортируем ещё раз
        var list = hd.human.ToList();
        var jaw = new HumanBone { humanName = "Jaw", boneName = "Jaw" };
        jaw.limit.useDefaultValues = true;
        list.Add(jaw);
        hd.human = list.ToArray();
        string path = assetPath;
        EditorApplication.delayCall += () =>
        {
            var again = (ModelImporter)AssetImporter.GetAtPath(path);
            if (again == null) return;
            again.humanDescription = hd;
            again.SaveAndReimport();
        };
    }
}
