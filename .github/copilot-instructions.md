# Copilot instrukciók – GPU beadandó (ELTE IK, GPGPU)

> Élő dokumentum: minden új, a projekthez hasznos információt ide kell felvezetni (döntések, mérések, hibák, tanulságok). A felhasználó magyarul kommunikál; válaszolj magyarul, a kódkommentek és azonosítók lehetnek angolul.

## 1. Kontextus
- Kurzus: ELTE IK GPGPU. Oktató: Ivan Eichhardt (Teams), Vad Viktor (vad@inf.elte.hu). Kurzusoldal: cv.inf.elte.hu
- Választott feladat: **11. Contour lines on the GPU** (max 85%) – magassági térkép izovonalai marching squares algoritmussal GPU-n.
- Két rész: (A) **prezentáció** (opcionális, max 5 perc videó, ~7 dia, saját hang, max 10%), (B) **beadandó megoldás**.
- Egyéni munka (nincs társ megadva). Plágium = 0%.

## 2. Feladat leírása (11-es feladat, kivonat a PDF-ből)
- Bemenet: magassági térkép szövegfájlban (szóköz = értékek elválasztója, **dupla újsor** = sorok elválasztója), méterben. Mintafájlok: http://u235axe.web.elte.hu/GPUCourse/Contours/
- Algoritmus: **marching squares** (https://en.wikipedia.org/wiki/Marching_squares); használjunk **shared memory-t és textúrákat** a gyorsításhoz.
- Kimenet: magassági térkép **magasság szerint színezve**, rajta az izovonalak szakaszokként, **50 m egész többszöröseinél**. Statikus kép (png/jpeg, pl. `stb_image_write.h`) VAGY OpenGL képernyőkimenet kötelező.
- Pontozás: helyes marching squares (30%) + kép kimenet (+10%) + OpenGL kimenet (+15%).
- Kiegészítő: nyílt/zárt **Bézier-görbék** a szakaszok simítására. Ehhez sávdiagonális (tridiagonális/ciklikus) egyenletrendszert kell megoldani: CUDA könyvtárral +5%, **saját párhuzamos solver +15%**; a Bézier **valódi rasterizálása** (nem sűrű szakaszokkal közelítés) +10%.
- Források: codeproject "Draw a Smooth Curve through a Set of 2D Points with Bezier Primitives" és "Draw Closed Smooth Curve with Bezier Spline"; Bresenham-féle görbe rasterizálás: http://members.chello.at/easyfilter/bresenham.pdf
- A feladat plafonja 85%. A felsorolt tételek összege (30+10+15 alap, +15 saját solver, +10 rasterizálás) 80%; a maradék 5% forrása a PDF-ben nem szerepel egyértelműen (a könyvtáras solver +5% alternatíva a sajáthoz).

## 3. Általános minimum elfogadási feltételek (a PDF 1. oldalából)
1. **GIT**: iteratív fejlesztést tükröző history; nem fogadnak el egyetlen "final" commitot / kevés nagy commitot. Gyakori, kicsi, beszédes commitok kellenek.
2. **Technikai dokumentáció** (riport): tervezési szempontok és optimalizációs döntések indoklása.
3. **Teljesítményelemzés**: tesztelési eredmények, **grafikonok** több tesztesetre.
- Jegyek: 0–50% = 1, (50,60] = 2, (60,70] = 3, (70,80] = 4, 80%+ = 5. Az órai pontok százalékban hozzáadódnak.

### Opcionális extra pontok
- Korai félévi 5 perces prezentáció a párhuzamos algoritmus-/designtervekről (~10%).
- Tiszta, jól kommentezett kód (+2%).
- Shared memory + work group + szinkronizáció helyes használata (+3%); minimum: összehasonlítás naiv megoldással.
- Részletes dokumentáció (+2%): shared mem, work group, memóriahatékonyság, cache-barátság, work-efficiency, párhuzamos adatszerkezetek, streaming; minden mérföldkőnél indoklás + inkrementális teljesítmény-összehasonlítás.
- Platformfüggetlenség: több OS (+3%), több compute eszköz (+2%).
- Multi-GPU / multi-device (utóbbi csak OpenCL) (+5%).
- CPU-összehasonlítás: szekvenciális (+1%), többszálú (+1%), harmadik fél CPU/GPU implementációja (+1%).

## 4. Prezentáció követelményei (Prezentáció/feladat.txt)
- ~7 dia, max 5 perc videó, saját hang (felgyorsított videó nem elfogadott). Egy feladatról egy prezentáció.
- Tartalom: (1) Címlap: feladat sorszáma, neve, készítő, Neptun-kód; (2) a feladat bemutatása (értse, utánanézett); (3) a párhuzamosítás bemutatása – ábrák, pszeudokód, nem forráskód; (4) a párhuzamosításban rejlő kihívások (szinkronizáció, work group-ok stb.).
- Diák ne legyenek zsúfoltak: címszavak, nem novella.
- A párhuzamosítandó algoritmusokat saját kezűleg, alacsony szinten (OpenCL/HIP/CUDA) kell megvalósítani; keretrendszerek használhatók (pl. kép I/O, ablakkezelés).

## 5. Környezet (felmérve 2026-11-08)
- OS: Windows. Munkakönyvtár: `C:\Users\User\Desktop\GPU Bead`. Shell: Windows PowerShell 5-ös szintaxis (nincs `&&`, `||`).
- GPU: **csak Intel HD Graphics 520** (integrált). **Nincs NVIDIA GPU**, nincs `nvcc`/CUDA, nincs `nvidia-smi`.
- `OpenCL.dll` megtalálható a System32-ben → **OpenCL** a reális választás (az Intel HD 520 támogat OpenCL 2.0-t – ellenőrizni). CUDA csak elméleti szinten jöhet szóba, futtatni nem lehet.
- Fordítók a PATH-on: **nincs** (`cl`, `g++`, `clang`, `cmake` hiányzik). Python 3.13.2 elérhető (`python -m pip` működik, `pip` önállóan nem).
- Teendő: C/C++ toolchain telepítése (pl. VS Build Tools / MSYS2 mingw-w64), OpenCL headerek + ICD loader (Khronos), GLFW/GLEW vagy hasonló az OpenGL-hez.
- Python `pypdf` telepítve (PDF olvasáshoz).
- A `.git` mappa létezik, `main` ág, még nincs commit.

## 6. PDF-ek olvasása
- A PDF-ek olvashatók: `python -m pip install pypdf`, majd `PdfReader(...).pages[i].extract_text(extraction_mode='layout')` (az alapmód szavanként tördel; a `layout` mód olvasható). `PYTHONIOENCODING=utf-8` kell a magyar kimenethez.
- A kinyert szöveget ideiglenesen a `%TEMP%` alá tedd, ne a repóba.
- Kurzusanyagok az `Órai anyag/` mappában (gitignore-olva): `GPGPU homework assignments.pdf` (feladatok), `EA diák/` (GPGPU Arch 01–07: számábrázolás, numerika, CPU, GPU architektúrák, AMD RDNA, NVIDIA generációk, Ampere; EA1-2, 2_ELTE_IK_GPU_Ea_3).

## 7. Repó szerkezet (jelenlegi / tervezett)
- `Prezentáció/feladat.txt` – prezentáció követelmények.
- `Beadandó/` – ide kerül a megoldás (üres).
- `Órai anyag/` – kurzusanyag, **gitignore-olt**.
- `.gitignore` – C/C++ szabályok + `Órai anyag/` + ez az instrukciós fájl.
- Tervezett: `Beadandó/src/` (host + kernelek), `Beadandó/data/` (letöltött térképek, gitignore: `data/*.txt`), `Beadandó/docs/` (riport, grafikonok), `Beadandó/bench/` (mérőscriptek).

## 8. Munkamódszer / konvenciók
- Gyakori, kis commitok, egyértelmű üzenettel (a history maga követelmény). Commit trailer: `Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>`.
- Minden optimalizációs lépésnél: naiv verzió → optimalizált verzió, mérés (idő, GB/s), indoklás. A méréseket mentsd CSV-be a grafikonokhoz.
- Kódban csak a nem triviális részeket kommentezd, de a kód legyen tiszta (extra pont).
- A kernel-implementáció legyen saját; külső könyvtár csak I/O-ra, ablakkezelésre és (opcionálisan) a Bézier-solver összehasonlítására.
- Ne commitolj titkot, nagy bináris adatot, a kurzusanyagot.

## 9. Nyitott kérdések / döntések
- [ ] API: OpenCL (javasolt a hardver miatt) vs. CUDA vs. HIP.
- [ ] Kimenet: PNG elsőként, OpenGL (OpenCL–GL interop) másodikként.
- [ ] Bézier rész vállalása (tridiagonális/ciklikus solver: pl. cyclic reduction / PCR).
- [ ] Teszt adatok letöltése a mintakönyvtárból, méretek felmérése.
- [ ] Név és Neptun-kód a prezentáció címlapjára (felhasználótól kérni).

## 10. Naplózás (bővítendő)
- 2026-11-08: Projekt felmérve; 11-es feladat követelményei kinyerve a PDF-ből; `.gitignore` és ez a fájl létrehozva.
