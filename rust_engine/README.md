# `mahjong_rust` — 血战到底 Rust 核心引擎（Windows / Linux 通用）

将 `engine/`（发牌、换三张、定缺、行牌、碰/明暗补杠、抢杠胡、呼叫转移、过胡加番解锁、海底、流局查叫与未听牌退税）1:1 移植到 Rust，并通过 PyO3 暴露给 Python。

从 0.3.0 起，碰后立即明杠和延迟补杠的每家支付倍数分别由 `ming_gang_each` 和 `buji_gang_each` 控制，默认值为 1 和 0。更新后需重新构建扩展，训练及竞技场入口会传入当前房规。

## Windows 本地编译步骤

1. **安装 Rust 工具链**（如尚未安装）：
   - 下载并运行 [rustup-init.exe](https://rustup.rs/)（默认选 MSVC 工具链；若提示缺少 C++ Build Tools，按提示勾选“使用 C++ 的桌面开发”即可）。
   - 重新打开终端，确认 `rustc --version` 和 `cargo --version` 正常输出。

2. **在当前 Python 虚拟环境中安装 `maturin` 并编译安装扩展**：
   ```powershell
   pip install maturin
   cd rust_engine
   maturin develop --release
   cd ..
   ```

3. **运行 1,000 局 Python vs Rust 逐帧零误差对照测试 + 速度基准**：
   ```powershell
   python tests/test_rust_engine_parity.py --games 1000 --bench 5000
   ```
   全部通过即表示 Rust 引擎与 Python `engine/` 在规则、合法动作、算分、查叫结算上 **100% 一致**。
