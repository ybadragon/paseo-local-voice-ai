using System;
using System.Diagnostics;
using System.IO;

static class Program {
  static string FindNode() {
    string[] preferred = new[] {
      @"C:\Users\brian\AppData\Local\Author Software\nvm\installs\v26.13.1\node.exe",
      @"C:\Users\brian\AppData\Local\Author Software\nvm\.shim\node.exe",
      @"C:\Program Files\nodejs\node.exe"
    };
    foreach (string p in preferred) {
      if (File.Exists(p)) return p;
    }
    string pathEnv = Environment.GetEnvironmentVariable("PATH") ?? "";
    foreach (string dir in pathEnv.Split(';')) {
      if (string.IsNullOrWhiteSpace(dir)) continue;
      try {
        string candidate = Path.Combine(dir.Trim(), "node.exe");
        if (File.Exists(candidate)) return candidate;
      } catch {}
    }
    return null;
  }

  [STAThread]
  static int Main() {
    string baseDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');
    string logPath = Path.Combine(baseDir, "launcher.log");
    try {
      string nodeExe = FindNode();
      if (nodeExe == null) {
        File.AppendAllText(logPath, DateTime.UtcNow.ToString("o") + " node.exe not found\r\n");
        return 1;
      }
      string serverJs = Path.Combine(baseDir, "server.mjs");
      if (!File.Exists(serverJs)) {
        File.AppendAllText(logPath, DateTime.UtcNow.ToString("o") + " server.mjs not found\r\n");
        return 1;
      }
      var psi = new ProcessStartInfo {
        FileName = nodeExe,
        Arguments = "\"" + serverJs + "\"",
        WorkingDirectory = baseDir,
        UseShellExecute = false,
        CreateNoWindow = true,
        WindowStyle = ProcessWindowStyle.Hidden
      };
      Process.Start(psi);
      return 0;
    } catch (Exception ex) {
      try {
        File.AppendAllText(logPath, DateTime.UtcNow.ToString("o") + " " + ex + "\r\n");
      } catch {}
      return 1;
    }
  }
}
