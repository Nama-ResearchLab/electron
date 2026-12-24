class Electron < Formula
  desc "Pure Rust CPU inference engine with self-healing ABFT and memory budget guards"
  homepage "https://nama-researchlab.github.io/electron/"
  url "https://github.com/Nama-ResearchLab/electron/archive/refs/tags/v0.1.1.tar.gz"
  license "Apache-2.0"
  head "https://github.com/Nama-ResearchLab/electron.git", branch: "main"

  depends_on "rust" => :build

  def install
    system "cargo", "install", *std_cargo_args
  end

  service do
    run [opt_bin/"electron", "update", "--watch", "--apply", "--interval", "3600"]
    keep_alive true
    log_path var/"log/electron-updater.log"
    error_log_path var/"log/electron-updater.err.log"
  end

  test do
    assert_match "usage: electron", shell_output("#{bin}/electron --help 2>&1")
  end
end
