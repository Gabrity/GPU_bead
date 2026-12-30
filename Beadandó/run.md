# Fordítás és futtatás

NVIDIA GPU-val és CUDA Toolkittel rendelkező Windows-gépen, a Visual Studio
fejlesztői PowerShelljében:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
& "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -SkipAutomaticLocation
cd Beadandó
cmake -S . -B build -G Ninja
cmake --build build
.\build\contours.exe
```

A konfigurálást (`cmake -S . -B build -G Ninja`) elég egyszer lefuttatni,
utána a `cmake --build build` újrafordítja a módosult fájlokat.