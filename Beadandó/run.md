# Fordítás és futtatás

## 1. Fejlesztői környezet betöltése
Minden új PowerShell-ablakban egyszer (a `cl`, `cmake`, `ninja` csak így érhető el):

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
& "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -SkipAutomaticLocation
```

## 2. Fordítás
```powershell
cd C:\Users\komba\Desktop\GPU_bead\Beadandó
cmake -S . -B build -G Ninja
cmake --build build
```
A konfigurálást (`cmake -S . -B build ...`) elég egyszer lefuttatni, utána a `cmake --build build` újrafordítja a módosult fájlokat.

## 3. Futtatás
Munkakönyvtár: `Beadandó\`

```powershell
.\build\contours.exe
```

Várt kimenet: a beépített minta adatai (`10 x 10`, 100–300 m), majd a CUDA-eszköz adatai és nyolc `Hello from GPU thread ...` sor. A szálak sorainak sorrendje változhat.

A program a beépített mintát használja és automatikusan elindítja a GPU-tesztet. CUDA-hiba esetén hibaüzenetet ad és nem nulla státusszal tér vissza.

## Egyfájlos futtatás

A gyökérben lévő `main.cpp` az egyfájlos változat, online CUDA-futtatóba feltölthető. Argumentum nélkül indítva ugyanúgy megjeleníti a mintát és futtatja a GPU-tesztet. Szimulációs környezetben a sikeres futás nem feltétlenül bizonyítja valódi GPU használatát.

## Hibaelhárítás
- Ha az `nvcc` nem található, nyiss új ablakot, vagy töltsd be a PATH-ot az adott ablakba:
  ```powershell
  $env:Path += ';' + [Environment]::GetEnvironmentVariable('Path','Machine')
  ```
- Ha a CMake a `build` mappában régi beállításokra panaszkodik, töröld a `build` mappát, és konfiguráld újra.
