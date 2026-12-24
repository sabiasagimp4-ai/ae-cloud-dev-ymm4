// Loads every packed plug-in next to the real YMM4 DLLs (no YMM4 window):
//   PluginCheck <YMM4 folder> <folder that holds one folder per plug-in>
// For each: create the effect, load its native DLL through the plug-in's own
// resolver and compare the ABI version. Nothing is drawn.
using System.IO;
using System.Reflection;
using System.Runtime.Loader;

string ymm4 = Path.GetFullPath(args[0]), plugins = Path.GetFullPath(args[1]);
AssemblyLoadContext.Default.Resolving += (context, name) =>
{
    var path = Path.Combine(ymm4, name.Name + ".dll");
    return File.Exists(path) ? context.LoadFromAssemblyPath(path) : null;
};
const BindingFlags Any = BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic;
int bad = 0, good = 0;
var thread = new Thread(() =>
{
    foreach (var dir in Directory.GetDirectories(plugins).Order())
    {
        var name = Path.GetFileName(dir);
        try
        {
            var assembly = AssemblyLoadContext.Default.LoadFromAssemblyPath(Path.Combine(dir, name + ".dll"));
            var type = assembly.GetTypes().Single(t => !t.IsAbstract && t.BaseType?.Name == "VideoEffectBase");
            var effect = Activator.CreateInstance(type)!;
            var label = type.GetProperty("Label")!.GetValue(effect);
            var native = assembly.GetTypes().Single(t => t.Name == "NativeMethods");
            var abi = (uint)native.GetMethod("AbiVersion", Any)!.Invoke(null, null)!;
            var expected = (uint)native.GetField("ExpectedAbiVersion", Any)!.GetValue(null)!;
            if (abi != expected) throw new Exception($"ABI {abi}, expected {expected}");
            var mode = name == "SikiitiYmm4" ? $" Mode={type.GetProperty("Mode")!.GetValue(effect)}" : "";
            Console.WriteLine($"ok   {name} [{label}] abi={abi}{mode}");
            good++;
        }
        catch (Exception e)
        {
            Console.WriteLine($"FAIL {name}: {(e as TargetInvocationException)?.InnerException ?? e}");
            bad++;
        }
    }
});
thread.SetApartmentState(ApartmentState.STA);
thread.Start();
thread.Join();
// A project saved with another Mode must keep it: YMM4's own save format
// writes the value even when it is the default, and reads it back.
{
    var json = AssemblyLoadContext.Default.LoadFromAssemblyPath(Path.Combine(ymm4, "YukkuriMovieMaker.Plugin.dll"))
        .GetType("YukkuriMovieMaker.Json.Json", true)!;
    var type = AssemblyLoadContext.Default.Assemblies.Single(a => a.GetName().Name == "SikiitiYmm4").GetTypes()
        .Single(t => t.BaseType?.Name == "VideoEffectBase");
    var mode = type.GetProperty("Mode")!;
    foreach (var value in new[] { "Alpha", "Luminance", "Hue" })
    {
        var effect = Activator.CreateInstance(type)!;
        mode.SetValue(effect, Enum.Parse(mode.PropertyType, value));
        var text = (string)json.GetMethod("GetJsonText", Any)!.MakeGenericMethod(type).Invoke(null, [effect, null])!;
        var back = json.GetMethod("LoadFromText", Any)!.MakeGenericMethod(type).Invoke(null, [text]);
        var line = text.Split('\n').FirstOrDefault(l => l.Contains("\"Mode\""))?.Trim();
        var kept = line is not null && $"{mode.GetValue(back)}" == value;
        Console.WriteLine($"{(kept ? "ok  " : "FAIL")} Sikiiti saved as {value}: {line ?? "Mode is not written"}, read back as {mode.GetValue(back)}");
        if (!kept) bad++;
    }
}
Console.WriteLine($"{good} loaded, {bad} failed");
return bad == 0 && good == 44 ? 0 : 1;
