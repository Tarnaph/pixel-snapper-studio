# Build Local no Windows (sem Visual Studio — via `rust-lld` + `xwin`)

Neste PC não há Visual Studio / C++ Build Tools instalado. O build Rust (`x86_64-pc-windows-msvc`) funciona usando o **`rust-lld.exe`** embutido no toolchain Rust + as bibliotecas CRT/Windows SDK baixadas pelo **`xwin`** em `%LOCALAPPDATA%\xwin`.

> **Importante:** definir `CARGO_TARGET_DIR` fora do OneDrive (ex.: `$env:TEMP\pss-target`) evita falhas de permissão/lock do OneDrive em scripts de build como `autocfg` / `num-traits`.

## Comando pronto (PowerShell)

```powershell
# 1. Entrar na pasta do projeto
Set-Location "$PSScriptRoot" # ou caminho do pixel-snapper-studio-main

# 2. Configurar linker (rust-lld.exe) e libs do xwin
$env:CARGO_TARGET_DIR = "$env:TEMP\pss-target"
$env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER = "$env:USERPROFILE\.rustup\toolchains\stable-x86_64-pc-windows-msvc\lib\rustlib\x86_64-pc-windows-msvc\bin\rust-lld.exe"
$env:LIB = "$env:LOCALAPPDATA\xwin\VC\Tools\MSVC\14.44.17.14\lib\x64;$env:LOCALAPPDATA\xwin\Windows Kits\10\Lib\10.0.26100\ucrt\x64;$env:LOCALAPPDATA\xwin\Windows Kits\10\Lib\10.0.26100\um\x64"

# 3. Validar compilação rápida
cargo check --bin spritefusion-pixel-snapper-studio

# 4. Compilar release otimizado
cargo build --release --bin spritefusion-pixel-snapper-studio
```

## Atualizar o executável instalado

Com o Pixel Snapper Studio fechado:

```powershell
$built = "$env:TEMP\pss-target\release\spritefusion-pixel-snapper-studio.exe"
Copy-Item -Force $built "$env:LOCALAPPDATA\Programs\Pixel Snapper Studio\spritefusion-pixel-snapper-studio.exe"
```

## Notas
- Use **`rust-lld.exe`** (e **não** `gcc-ld\lld-link.exe`), pois o `rustc` passa `-flavor link` automaticamente.
- Se a versão do MSVC/SDK dentro de `%LOCALAPPDATA%\xwin` mudar no futuro, basta ajustar os números `14.44.17.14` / `10.0.26100` em `$env:LIB`.
