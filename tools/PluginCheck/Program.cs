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
// TEMP: how does YMM4 save an effect?
foreach (var dll in Directory.GetFiles(ymm4, "YukkuriMovieMaker*.dll"))
{
    Type[] types;
    try { types = AssemblyLoadContext.Default.LoadFromAssemblyPath(dll).GetTypes(); }
    catch (ReflectionTypeLoadException e) { types = e.Types.Where(t => t is not null).ToArray()!; }
    catch { continue; }
    foreach (var t in types.Where(t => t.Name.Contains("Json") && !t.Name.Contains('<')))
        Console.WriteLine($"{Path.GetFileName(dll)} {t.FullName}: " + string.Join(" | ", t.GetMethods(Any | BindingFlags.DeclaredOnly).Select(m => m.ToString())));
}
Console.WriteLine($"{good} loaded, {bad} failed");
return bad == 0 && good == 44 ? 0 : 1;
