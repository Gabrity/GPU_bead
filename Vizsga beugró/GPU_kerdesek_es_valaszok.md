# GPU 04–06: becsült beugrókérdések és kidolgozott válaszok

**Ezek nem hivatalos vizsgakérdések, hanem a diasorok alapján készített becslések.** A cél nem a válaszok bemagolása, hanem annak megértése, hogy az egyes fogalmak hogyan kapcsolódnak egymáshoz.

## Források és az értelmezés korlátai

- **04 – általános GPU-architektúra:** [a rendelkezésre álló szöveges export](<../Órai anyag/EA diák/txt/GPGPU Arch 04 - General GPU architectures.txt>). A PDF a jelenlegi munkafában nem érhető el. A „04, 9. oldal” típusú hivatkozás itt az export lapelválasztóival számolt oldalra vonatkozik; az export régebbi, az eredeti képi ábrákat nem őrzi meg.
- **05 – AMD RDNA:** [aktuális PDF](<../Órai anyag/EA diák/GPGPU Arch 05 - AMD RDNA GPUs.pdf>), 187 PDF-oldal. Az állomány címe 05, a címlapján viszont „04” szerepel. A hivatkozások a PDF-oldalak sorszámai, nem a címlapon szereplő előadásszám.
- **06 – NVIDIA GPU-generációk:** [aktuális PDF](<../Órai anyag/EA diák/GPGPU Arch 06 - NVIDIA GPU generations.pdf>), 153 PDF-oldal.

A 05 és 06 PDF-eket a régebbi TXT-exportjaik helyett vizsgáltam: a PDF a mérvadó, a régi export nem bizonyítja az aktuális változat tartalmát. A PDF-ek szövege géppel lett kinyerve: sok dia elsősorban **ábra**, amelyből a képi részletek, feliratok vagy az egymásra épülő animációk nem feltétlenül rekonstruálhatók. Ezért a válaszok nem állítják, hogy minden ábrát teljesen feldolgoztak. A diaszám mindig 1-től számított PDF-oldal, illetve a 04 esetén exportoldal.

A **Kiegészítés** jelölés a megértést segítő saját példát, következtetést vagy pontosítást jelöli, nem azt, hogy az az adott dián szó szerint szerepel. Az architektúraszámok gyakran egyetlen bemutatott chipre vagy konfigurációra vonatkoznak, nem minden azonos generációjú termékre.

---

## I. GPU 04 – általános GPU-architektúra

### 1. Miért jöttek létre a GPU-k, és hogyan lettek általános számításra is használhatók?

**Válasz:** Eredetileg a grafikai feldolgozást gyorsították: sok geometriai elemhez, illetve képponthoz hasonló műveleteket kellett végezni. A korai eszközök még nem a teljes grafikai folyamatot számolták; például egyes előkészítő átalakítások a CPU-n maradtak. Később egyre több lépés került a GPU-ra, a programozható feldolgozóegységek pedig általános célú feladatokban is használhatóvá váltak. Ez a GPGPU.

**Kiegészítés:** Az, hogy egy feladat nem rajzol képet, még nem zárja ki a GPU-t: ha sok adatelemen hasonló számítást kell végezni, megfelelő megvalósítással jól illeszkedhet hozzá.

*Forrás: 04, 9. oldal.*

### 2. Mi a különbség a régi, specializált és az egységesített shaderarchitektúra között?

**Válasz:** A régi felépítésben külön egységek dolgoztak például a geometria csúcsain és a képet előállító fragmenseken. Ha az egyik fajta munka kevés volt, a neki fenntartott egységek kihasználatlanok maradhattak. Az **egységesített** architektúrában ugyanazok a programozható feldolgozók különböző feladatokat is kaphatnak, ezért a kapacitás rugalmasabban osztható meg. Ez nem jelenti azt, hogy az egész GPU kizárólag ilyen egységekből állna.

*Forrás: 04, 11. oldal; 06, 2–3. és 15. oldal.*

### 3. Milyen lépésekben vezeti le a dia a GPU-szerű feldolgozót egy CPU-magból?

**Válasz:** Az ábra gondolatmenete szerint először egyszerűsítjük az egyetlen szál gyorsítását szolgáló vezérlést, majd sok feldolgozóegységet alkalmazunk. Több műveletvégző egység osztozik az utasításfolyamon, és sok szál futási állapotát tartjuk készenlétben, hogy várakozáskor másik munkára lehessen váltani.

**Pontosítás:** Ez szemléltető levezetés, nem szó szerint minden konkrét GPU felépítése. A modern GPU-kban is vannak gyorsítótárak és összetett vezérlők; a „dobjunk ki minden cache-t” a dia egyszerűsítő gondolatkísérlete.

*Forrás: 04, 12. és 16–20., 33. oldal. A 17–19. oldal ábráinak részletei a szöveges exportból nem ellenőrizhetők.*

### 4. Mi az adatpárhuzamosság és a SIMD?

**Válasz:** **Adatpárhuzamosságról** beszélünk, ha ugyanazt a műveletet sok különböző adatelemen végezzük. A **SIMD** – egy utasítás, több adat – olyan végrehajtási megközelítés, amelyben egy utasítás több adatsávon dolgozik.

**Kiegészítés – példa:** négy adatsáv az `[1, 2, 3, 4]` elemeihez egyszerre 10-et adhat: az eredmény `[11, 12, 13, 14]`. A 04. diasor példájában 16 darab 8 széles utasításfolyam együtt 16 × 8 = 128 műveleti helyet jelent; ez elméleti párhuzamosság, nem minden program mért teljesítménye.

*Forrás: 04, 20. és 23. oldal.*

### 5. Mit jelent az explicit és az implicit vektorizálás?

**Válasz:** Explicit vektorizáláskor a programozó vektorműveleteket, például SSE- vagy AVX-műveleteket használ, és egy utasításban több elemet kezel. Implicit megközelítésnél a programozó egy-egy szál szemszögéből írja le a számítást, a rendszer pedig több hasonló szálat együtt hajt végre.

**Kiegészítés:** A kettő nem azt jelenti, hogy az egyikben szükségképpen több a számítás. A különbség abban van, hogyan fejezzük ki és szervezzük meg a párhuzamosságot. A diasor SSE-példája külön jelzi a *strict aliasing* megsértésének veszélyét: egy mutató tetszőleges más típusúként való értelmezése C/C++ nyelven nem mindig szabályos.

*Forrás: 04, 27–31. oldal. A 29–31. oldal kódábráinak részletei a szöveges exportból nem ellenőrizhetők.*

### 6. Mi az elágazási divergencia, és miért számít?

**Válasz:** Ha egy együtt végrehajtott szálcsoport tagjai ugyanannál az `if` feltételnél eltérő ágra jutnak, **divergenciáról** beszélünk. A közös végrehajtó erőforrás ilyenkor az egyik ág utasításainál csak az odatartozó sávokat, a másik ágban pedig a többit használhatja. Az inaktív sávok az adott ágon nem végeznek hasznos munkát.

**Kiegészítés – példa:** négy sávból kettő az A, kettő a B ágat választja. Ha mindkét ág egyforma munkát igényel, és külön kell végrehajtani őket, az összes sáv egyszerre csak a munka egyik felében aktív. Az elágazás nem mindig okoz tényleges ugrást: a fordító rövid ágakat például feltételes kiválasztássá is alakíthat.

*Forrás: 04, 32. oldal – az elágazás ábrája szövegesen nem rekonstruálható; 05, 103–109. oldal – feltételes kiválasztás példája, nem a két ág szerializált végrehajtásának bizonyítéka.*

### 7. Mi a késleltetés elrejtése, és mitől különbözik egy művelet gyorsításától?

**Válasz:** A **késleltetés** a művelet indítása és az eredmény felhasználhatósága közötti idő. Ha egy szál például memóriaolvasásra vár, a feldolgozóegység más, már készen álló szálcsoportot futtathat. Így a várakozás egy részét más hasznos munka fedi el.

**Kiegészítés:** Ettől maga a memóriaolvasás nem lesz feltétlenül gyorsabb. Ha nincs másik futásra kész csoport, vagy minden csoport ugyanarra az erőforrásra vár, az egység leállhat. A sok szál önmagában nem garancia nagy teljesítményre.

*Forrás: 04, 33–40. oldal. A 34–40. oldal ábráinak részletei a szöveges exportból nem ellenőrizhetők.*

### 8. Mi a végrehajtási kontextus, és miért korlátozza a regiszterhasználat a párhuzamosságot?

**Válasz:** A végrehajtási kontextus az a tárolt állapot, amelyből egy szál vagy szálcsoport folytatni tudja a munkáját; a dián különösen a gyors regiszterekben tárolt állapot fontos. A regiszterek száma véges. Ha egy szál sokat igényel belőlük, kevesebb szál vagy szálcsoport állapota fér el egyszerre, ezért kevesebb másik munka állhat rendelkezésre várakozás közben.

**Kiegészítés – példa:** ha egy egyszerűsített egységnek 100 regisztere van, és egy munka 20-at foglal, legfeljebb 5 ilyen munka fér be; 25 regiszterrel legfeljebb 4. A valódi kiosztásnál más korlátok és kiosztási egységek is számítanak.

*Forrás: 04, 15. és 38–40. oldal; a 38–40. oldal ábráinak részletei a szöveges exportból nem ellenőrizhetők; 05, 42–46. oldal.*

---

## II. GPU 05 – AMD RDNA és alacsony szintű végrehajtás

### 9. Milyen fő részekkel indul az RDNA bemutatása?

**Válasz:** A diasor megkülönbözteti a **memóriavezérlőt**, a **parancsfeldolgozót** és az adatpárhuzamos feldolgozót. A memóriavezérlő az eszközmemóriához és a megadott rendszermemória-területekhez kapcsolódó hozzáféréseket kezeli. A parancsfeldolgozó a gazdagép által megadott parancsokat olvassa és kezeli; a számítás befejezését megszakítással is jelezheti.

**Kiegészítés:** A *host* itt a GPU munkáját indító gazdagépes oldal, tipikusan a CPU és a programja; nem azonos a GPU egyik számolóegységével.

*Forrás: 05, 7–10. oldal.*

### 10. Mi a wavefront, és miben különbözik a workgrouptól?

**Válasz:** A **wavefront** AMD-s elnevezés az együtt kezelt, ütemezett szálcsoportra. A bemutatott RDNA-n egy wavefront 32 vagy 64 szálas módban működhet. A **workgroup** a programozó által szervezett nagyobb munkacsoport; egy vagy több wavefrontot tartalmazhat. A csoport szálai bizonyos erőforrásokon osztozhatnak, és szinkronizálhatnak egymással.

**Kiegészítés:** 128 szálas workgroup wave32 módban 4 wavefrontra bomlik. A wavefront nem ugyanaz, mint egy workgroup, és a workgroup nem feltétlenül egyetlen utasítással fut le.

*Forrás: 05, 13. oldal.*

### 11. Mi a WGP és a SIMD32 kapcsolata?

**Válasz:** A **WGP** (*workgroup processor*) a bemutatott RDNA-szervezés egyik nagyobb feldolgozóegysége. A diasor WGP-ábrájában négy SIMD32, közös erőforrások, valamint textúrázási és gyorsítótár-elemek szerepelnek. A **SIMD32** végrehajtó 32 sáv szélességű; a wavefrontok utasításait ennek erőforrásain ütemezik.

**Kiegészítés:** A 32 széles végrehajtó létezése nem azt jelenti, hogy a teljes GPU-ban csak 32 szál lehet egyszerre folyamatban. Sok wavefront állapota lehet tárolva, és különböző egységek is dolgozhatnak.

*Forrás: 05, 14–17. és 21–31. oldal; az elrendezés ábráinak csak a szöveges része ellenőrizhető.*

### 12. Mit jelent az I$, K$ és V$ a példában?

**Válasz:** Az **I$** utasítás-gyorsítótár: az elvégzendő utasításokat tárolja. A **K$** a konstans skalár gyorsítótár: a wavefront szintjén közös jellegű értékek elérését támogatja. A **V$** vektoradatok gyorsítótára, amelynél a szálak adatkéréseinek címei is számítanak. A bemutatott WGP-ben az I$ és a K$ négy SIMD32 között osztott erőforrás.

**Kiegészítés:** A cache a gyakran vagy a közelmúltban használt adat elérését gyorsíthatja, de nem ugyanaz, mint a programozó által külön kezelt, workgroupon belül megosztott LDS.

*Forrás: 05, 18–20. és 52–53. oldal.*

### 13. Mi a memória-kérések összevonása, a coalescing?

**Válasz:** Ha egy wavefront szálai egymáshoz közeli memóriacímekről olvasnak, a hardver több kérést közösen kezelhet. A bemutatott RDNA-s V$-nél a dia az azonos 128 bájtos cache-sorba eső címek szerinti csoportosítást említi.

**Kiegészítés – példa:** 32 szál egymás utáni, egyenként 4 bájtos `float` értéket olvas: összesen 128 bájtot. Ha a terület megfelelően illeszkedik, ez egy 128 bájtos sort érint; eltolással két sort is érinthet. A tényleges tranzakciók és költség a konkrét hardvertől és hozzáféréstől függnek; az egy cache-sor nem általános ígéret egyetlen fizikai tranzakcióra.

*Forrás: 05, 20. oldal.*

### 14. Mi az SGPR és a VGPR közötti különbség?

**Válasz:** Az **SGPR** skalár regiszter: a wavefront szempontjából közös értéket tárol. A **VGPR** vektorregiszter: a szálak saját értékeihez tartozó helyeket jelenti. A kétféle állomány fizikailag különbözik. A bemutatott wave32 modellben egy fizikai VGPR 32 darab, egyenként 4 bájtos szálankénti helyből áll.

**Kiegészítés – példa:** egy workgroup minden szála ugyanazt a bemeneti méretet használhatja skalár jelleggel; az egyes szálak indexe viszont eltérő, tehát vektorjellegű. Az, hogy a fordító egy adott változót ténylegesen hova tesz, a teljes programtól is függ.

*Forrás: 05, 33. és 35–42. oldal.*

### 15. Miért fontos a regiszterbank és a bankütközés?

**Válasz:** A bemutatott VGPR-állomány bankokra van osztva. Egy bank adott idő alatt csak korlátozott számú hozzáférést tud kezelni; ha ugyanakkor túl sok kérés esik ugyanarra a bankra, azok egy részét később kell kiszolgálni. Ezt **bankütközésnek** nevezzük, következménye szerializáció, vagyis egymás utáni kiszolgálás lehet.

**Kiegészítés:** Az, hogy két regiszter neve hasonló, nem elegendő a tényleges ütközés megjóslásához: a dia szerint a fizikai hozzárendelés pontos heurisztikája nincs nyilvánosan megadva.

*Forrás: 05, 43. oldal.*

### 16. Mi az occupancy, és hogyan befolyásolják a regiszterek?

**Válasz:** Az **occupancy** itt annak aránya, hogy a vizsgált végrehajtóegységen hány wavefront lehet egyszerre rezidens a maximálisan engedélyezetthez képest. A rezidens azt jelenti, hogy az állapotának erőforrásait lefoglalták; nem azt, hogy minden wavefront ugyanabban az órajelben ténylegesen számol.

A 05. diasor wave32 példájában legfeljebb 48 VGPR-rel 20 wavefront szerepel, 64 VGPR-rel 16: ez a táblázat szerint 100%, illetve 80%. A ténylegesen elérhető occupancyt más korlát, például az LDS-foglalás is csökkentheti. A magasabb occupancy segíthet a késleltetés elfedésében, de önmagában nem bizonyít gyorsabb programot.

*Forrás: 05, 42., 45–46. és 53. oldal.*

### 17. Mi a wave32 és a wave64 közötti alapvető kompromisszum?

**Válasz:** Wave32 módban egy wavefront legfeljebb 32, wave64 módban legfeljebb 64 szálat tartalmaz. Egy 32 sáv széles SIMD-en a wave64 vektorművelet két 32 szálas részben valósulhat meg. A szálankénti adatokhoz is több fizikai tároló szükséges; a dia ezért a regiszternyomás és az occupancy kérdését hangsúlyozza.

**Kiegészítés:** Ebből nem következik, hogy minden wave64 program pontosan fele olyan gyors, mint wave32-ben: az utasítások, erőforrások és a terhelés is számítanak. A diasor módokra vonatkozó alapértelmezéseit a bemutatott környezetre kell érteni, nem minden AMD GPU-ra.

*Forrás: 05, 42–46. oldal.*

### 18. Mi az LDS, és mi a kapcsolata a szinkronizációval és az occupancyval?

**Válasz:** Az **LDS** (*local data share*) a bemutatott AMD-architektúrában a workgroup szálai által megosztható, chipen belüli tároló. A szálak ide közös részeredményeket írhatnak. Ha egy szál a másik által írt értéket akarja használni, megfelelő csoportszintű szinkronizáció kellhet ahhoz, hogy az írás már megtörténjen és látható legyen.

A diasor WGP-példájában négy SIMD összesen 128 KB LDS-en osztozik. Ha egy workgroup sokat foglal ebből, kevesebb csoport fér be egyszerre, csökkentve az occupancyt. Az LDS megosztott munkaterület; nem azonos a globális memóriával vagy a regiszterrel.

*Forrás: 05, 52–53. oldal. A szinkronizációs magyarázat kiegészítés.*

### 19. Mit csinál az FMA, és miért lehet más az eredménye, mint külön szorzás és összeadás esetén?

**Válasz:** Az **FMA** (*fused multiply-add*) az `a × b + c` műveletet egyesítve végzi. A szorzatot nem kell előbb külön lebegőpontos eredménnyé kerekíteni, majd az összeadás után újra kerekíteni: a megfelelően definiált FMA a teljes művelet végén egyszer kerekít. Ez sok esetben pontosabb, és a bemutatott hardveren hatékony utasítás is lehet.

**Kiegészítés:** Mivel a kerekítés eltér, az FMA és a két külön művelet bitenként nem feltétlenül ad azonos eredményt. A tényleges sebesség függ a függőségektől és az adatellátástól is.

*Forrás: 05, 59. és 72. oldal. Az egyszeri kerekítés részlete nem szerepel a kinyert szövegben.*

### 20. Hogyan számítható lineáris interpoláció FMA-val?

**Válasz:** Az `a` és `b` közötti interpoláció képlete `a + t × (b − a)`. Először kiszámítjuk a különbséget, utána a szorzást és összeadást FMA is megvalósíthatja. A diasor `mix(a, b, t)` példája ilyen szerkezetet mutat.

**Kiegészítés – példa:** `a = 10`, `b = 18`, `t = 0,25` esetén `b − a = 8`, tehát `10 + 0,25 × 8 = 12`. `t = 0` az első, `t = 1` a második végpontot adja.

*Forrás: 05, 63–68. oldal.*

### 21. Mit jelent a full rate és a quarter rate? Azonos-e az áteresztőképesség és a késleltetés?

**Válasz:** A **full rate** a vizsgált egységen a dia által teljes sebességűnek nevezett utasításosztály; ilyen példaként egyszerű aritmetikai műveleteket említ, megfelelő operandusellátás mellett. A **quarter rate** utasításokhoz a dia szerint négyszer annyi végrehajtási ciklus tartozhat; ezek között speciális függvények is szerepelnek.

**Kiegészítés:** Az *áteresztőképesség* azt írja le, milyen sűrűn tudunk munkákat végezni; a *késleltetés* azt, hogy egy indított művelet eredményére mennyit kell várni. Egy futószalag új munkát akkor is fogadhat, amikor egy korábbi eredmény még nem készült el.

*Forrás: 05, 31. és 72. oldal.*

### 22. Miért nem biztos, hogy egy forráskódbeli `if` gépi elágazássá fordul?

**Válasz:** A fordító egy egyszerű választást feltételes értékkiválasztással is megoldhat: kiszámítja vagy rendelkezésre bocsátja a lehetséges értékeket, majd a feltétel alapján kiválasztja a megfelelőt. Az RDNA-példában a szálanként változó feltétel összehasonlítássá és `v_cndmask` utasításokká alakul; a közös, uniform feltétel más skalár utasításokat is használhat.

**Kiegészítés:** Nem általános szabály, hogy az `if` mindig olcsó vagy mindig elkerülendő. A generált kód és az ágak munkamennyisége dönti el, mi történik.

*Forrás: 05, 103–113. oldal.*

### 23. Mi történhet egy ciklussal, ha a futásszám konstans, uniform vagy szálanként eltérő?

**Válasz:** Konstans futásszám esetén a fordító felismerhet egyszerűsítést; a dián a 16-szori ismételt összeadás példája szorzásra alakul. Ha a futásszám futásidőben megadott, de a wavefront minden szálának közös, skalár vezérlés használható. Ha szálanként eltér, a ciklus különböző időpontokban érhet véget a sávok számára: aktív/inaktív sávok kezelése válhat szükségessé.

**Pontosítás:** Lebegőpontos összeadásnál az ismételt összeadás és a szorzás kerekítése eltérhet. Hogy az átalakítás megengedett-e, függ a fordítási és lebegőpontos szabályoktól; nem általános matematikai azonosság bitpontos eredményre.

*Forrás: 05, 114–144. oldal.*

### 24. Miért segíthet az előre kiszámítás és az FMA-ra alkalmas adat-előkészítés?

**Válasz:** Ha egy érték minden feldolgozott elemre ugyanaz, nem feltétlenül érdemes minden szálnak újra kiszámítania. A dia azt javasolja, hogy ilyen kifejezéseket lehetőség szerint előre számítsunk ki, és konstansként adjunk át.

**Kiegészítés – példa:** ha sok `x` értéket képezünk `[0,1]`-ről `[10,18]`-ra, előre kiszámíthatjuk a `18 − 10 = 8` különbséget, és minden elemre `x × 8 + 10`-et végzünk. Ez FMA-ra alkalmas. Hogy az előkészítés összességében megéri-e, a változás gyakoriságától, adatátadástól és méréstől is függ.

*Forrás: 05, 158–160. oldal.*

### 25. Mi az ISA, és mire jó a fordított GPU-kód megnézése?

**Válasz:** Az **ISA** (*instruction set architecture*) az adott gépi utasítások és látható működésük leírása. A magas szintű shader vagy kernel fordítója ezekhez illeszkedő alacsony szintű utasításokra alakítja a kódot. A diasor külön példákat ad skalár és vektor műveletekre, összehasonlításra, memóriabetöltésre és várakozásra.

A gépi kód vizsgálatából látható lehet például, hogy egy műveletet összevontak-e, ciklus maradt-e, vagy milyen betöltések történnek. Az eredmény fordító-, beállítás- és architektúrafüggő; nem szabad minden GPU-ra kiterjeszteni.

*Forrás: 05, 47–50., 80–93., 103–104., 111–113. és 173. oldal.*

### 26. Mit mutat a vektorösszeadás compute shaderének alacsony szintű példája?

**Válasz:** A magas szintű feladat: minden szál meghatározza az indexét, két bemeneti tömb megfelelő elemeit beolvassa, összeadja, majd kiírja az eredményt. A diasorban ehhez több lépés látható: címek és erőforrás-leírók kezelése, `buffer_load` betöltések, a befejezésre váró `s_waitcnt`, `v_add_f32`, majd `buffer_store`.

**Kiegészítés:** Ha a szomszédos szálak szomszédos elemeket dolgoznak fel, a hozzáférés összevonása kedvező lehet. A példában látott `wait` az utasítások közötti adatfüggőséget kezeli; nem azonos egy teljes workgroup szinkronizációs barrierével.

*Forrás: 05, 177–186. oldal.*

### 27. Miért nem garantált, hogy az FP16-adatok használata automatikusan gyorsít?

**Válasz:** Az FP16 kisebb, 16 bites lebegőpontos formátum, ezért adott esetben csökkentheti az adatmennyiséget, és egyes utasítások több ilyen adatot kezelhetnek. A diasor ugyanakkor különböző módokon csomagolt félpontosságú mátrixokat és eltérő fordított kódot mutat be: az adatlayout és a betöltési mód is számít.

**Kiegészítés:** A konverziók, a fordító által választott utasítások, a pontosságvesztés és a szűk keresztmetszet egyaránt fontosak. Az FP16 előnyét az adott hardveren és feladaton mérni és numerikusan ellenőrizni kell.

*Forrás: 05, 161–172. oldal.*

---

## III. GPU 06 – NVIDIA generációk

### 28. Miért váltott az NVIDIA az elkülönített feldolgozóegységekről egységes architektúrára?

**Válasz:** A GeForce 7800 bemutatásánál a dia rámutat: a külön vertex- és fragmentfeldolgozók aránya merev. Ha a jelenet az egyikből keveset, a másikból sokat igényel, az egyik egységtípus tétlen maradhat, miközben a másik szűk keresztmetszet. Az egységesített feldolgozók különféle shaderfeladatokra használhatók, így rugalmasabban osztható el a munka.

*Forrás: 06, 2–3. és 5–13. oldal.*

### 29. Mi a különbség a CUDA core, az SM és a warp között?

**Válasz:** A **CUDA core** egy műveletvégző feldolgozóelem elnevezése, nem teljes, önálló CPU-mag. Az **SM** (*streaming multiprocessor*) nagyobb végrehajtóegység: több feldolgozót, ütemezést, regisztereket és más erőforrásokat foglal össze. A **warp** a szálak ütemezési csoportja; a diasor NVIDIA-példájában 32 szálból áll.

**Kiegészítés:** Egy warp nem azonos egyetlen CUDA core-ral, és az SM-ben több warp is lehet rezidens. Az egyes generációkban eltér, hány sáv és milyen ütemezés dolgozza fel egy warp utasítását.

*Forrás: 06, 10., 13. és 16. oldal.*

### 30. Mit hozott a Tesla-generációs GeForce 8800 a bemutatott történetben?

**Válasz:** A GeForce 8800-nál már egységesített programozható feldolgozóelemek szerepelnek. A diasor 32 szálas warpot ír le, és bemutatja, hogy az SM-ek több warp állapotát tudják kezelni. Speciális függvényekhez külön **SFU**-kat is említ, és ehhez a generációhoz köti a CUDA megjelenését.

**Pontosítás:** A dián az SFU belső közelítési módszerével kapcsolatos rész kifejezetten találgatásként szerepel; nem szabad bizonyított hardverleírásként megtanulni.

*Forrás: 06, 5–13. oldal.*

### 31. Hogyan szerveződik a Fermi GF100, és miért nem ugyanaz egy GPC és egy SM?

**Válasz:** A **GPC** (*graphics processing cluster*) egy nagyobb grafikus feldolgozóegység, amely többek között SM-eket tartalmaz. Az SM-en belül vannak a számító és ütemező erőforrások. A diasor a teljes GF100-leírásban 4 GPC-t és GPC-nként 4 SM-et ad meg: ez összesen 16 SM. A bemutatott Fermi SM 32 CUDA core-t tartalmaz.

**Kiegészítés:** Ezek a teljes chipre vagy a dián megadott konfigurációra vonatkozó számok; egy konkrét forgalmazott termékben egységek letilthatók, így nem feltétlenül minden kapható kártya használja a teljes chipet.

*Forrás: 06, 15–16. és 19–21. oldal.*

### 32. Ha a Fermi warpja 32 szálas, miért beszél a dia két ciklusról egyes műveleteknél?

**Válasz:** Az ütemezett warp mérete nem szükségképpen egyezik az egy ciklusban kiszolgált végrehajtósávok számával. A diasor Fermi-példájában egy 16 egységből álló aritmetikai végrehajtóblokk a 32 szál megfelelő munkáját két ciklus alatt dolgozza fel. A négy SFU esetén 32 szál speciális művelete a példában nyolc ciklust vesz igénybe.

**Kiegészítés:** Ezek bemutatott kapacitásviszonyok, nem általános, minden utasításra és generációra érvényes végrehajtási idők. A tényleges időt függőségek és az ütemezés is módosíthatják.

*Forrás: 06, 20–21. oldal.*

### 33. Mi a különbség az L1 cache, a shared memory és az L2 cache között a Fermi példájában?

**Válasz:** Az **L1 cache** hardver által kezelt, az SM-hez közeli gyorsítótár. A **shared memory** a blokkon belül megosztott, programból kezelt munkaterület. A Fermi bemutatott 64 KB-os erőforrása a dián például 16 KB L1 + 48 KB shared vagy 48 KB L1 + 16 KB shared felosztásban használható. Az **L2 cache** nagyobb, az SM-ek között megosztott gyorsítótár; a GF100-példában 768 KB.

**Kiegészítés:** A shared memory tartalmának helyes közös használatához megfelelő szinkronizáció kellhet. Az L2 megosztása nem jelenti azt, hogy a különböző blokkok tetszőlegesen, szinkronizáció nélkül kommunikálhatnak.

*Forrás: 06, 23–24. oldal.*

### 34. Mit érdemes megjegyezni Keplerről és Maxwellről?

**Válasz:** A **Kepler** a dián a teljesítmény és az energiahatékonyság irányába fejlődik; a bemutatott SMX-ben 192 egyszeres pontosságú CUDA core szerepel. A dia az egy warpon belüli regiszteradat-cserét, a shuffle lehetőségét is említi.

A **Maxwell** bemutatott SMM-je 128 CUDA core-t használ, több külön ütemezővel és egyszerűsített szervezéssel; a hangsúly itt is az energiahatékonyságon van. A magok száma önmagában nem elegendő két generáció teljesítményének összehasonlításához.

**Pontosítás:** A shuffle a warp szálai közötti adatcserére szolgál; a dián szereplő „warpok között” megfogalmazást nem szabad általános warpok közötti kommunikációként értelmezni.

*Forrás: 06, 38–42. és 47–50. oldal.*

### 35. Mi a Pascalnál bemutatott HBM és NVLink célja, és miben különböznek?

**Válasz:** A **HBM** nagy sávszélességű, rétegezett memóriatechnológia; a diasor a Tesla P100 kapcsán említi. A GPU számára elérhető memória felépítéséről és adatátviteli képességéről szól. Az **NVLink** ezzel szemben nagy sávszélességű összeköttetés eszközök között, például megfelelő GPU-k közötti adatátvitelhez.

**Kiegészítés:** A két fogalom nem cserélhető fel: az egyik memória és csatlakozása, a másik összekapcsolási technológia. Nem minden Pascal-termék rendelkezik HBM-mel vagy NVLinkkel.

*Forrás: 06, 56. és 58–59. oldal.*

### 36. Mit jelent a közös virtuális címtér, és miért nem jelenti azt, hogy minden memória egyforma gyors?

**Válasz:** A virtuális cím a program által használt cím; egy közös virtuális címtérben a CPU és a GPU címkezelése egységesebben rendezhető. A Pascalról szóló dia közös CPU–GPU virtuális memóriateret említ.

**Kiegészítés:** A közös címezhetőség nem azt jelenti, hogy az adat fizikailag mindig ugyanott van, vagy hogy a CPU-, GPU- és eszközök közötti hozzáférés késleltetése és sávszélessége azonos. A tényleges elérhetőség, migráció és koherencia a platformtól és a használt API-tól függ.

*Forrás: 06, 64. oldal.*

### 37. Mi az adattömörítés és a dinamikus terheléselosztás lényege a Pascalról szóló részben?

**Válasz:** A színtömörítés bemutatott ötlete: egy képpontcsoporthoz referenciaértéket választunk, és az egyes színek helyett az attól való eltéréseket tároljuk, amennyiben azok tömörebben kódolhatók. Ez csökkentheti a továbbítandó adatmennyiséget. A dinamikus terheléselosztás pedig azt célozza, hogy a grafikus és számítási munka az aktuális igényekhez rugalmasabban jusson erőforráshoz.

**Kiegészítés:** A tömörítés haszna az adatoktól függ; a dinamikus megosztás sem teszi korlátlanná a végrehajtókapacitást.

*Forrás: 06, 60–61. oldal.*

### 38. Mi a Tensor Core, és miért nem általános helyettesítője minden CUDA core-nak?

**Válasz:** A Tensor Core mátrixműveletek gyorsítására specializált egység, amely kis mátrixblokkok szorzás-összeadását végzi. A Volta diáin vegyes FP16/FP32 pontosságú FMA-k szerepelnek. Ez különösen hasznos lehet olyan problémáknál, amelyek mátrixműveletekre alakíthatók.

**Kiegészítés – példa:** két `2×2`-es mátrix szorzásakor minden eredményelem több szorzat összege. Egy specializált egység ilyen mintázatokkal dolgozik, nem tetszőleges elágazásokkal vagy mindenféle adatstruktúrával. A támogatott méretek és formátumok generációnként eltérnek; a `2×2` csak szemléltetés.

*Forrás: 06, 67–71. oldal. A Tensor Core ábráinak részletei és a mátrixművelet a kinyert szövegből nem ellenőrizhetők.*

### 39. Mi a különbség az FP32, FP16 és TF32 között a tanult szempontból?

**Válasz:** Az FP32 és FP16 32, illetve 16 bites lebegőpontos formátumok; a rövidebb ábrázolás általában kevesebb tárolóhelyet, de más pontossági és értéktartománybeli korlátokat jelent. A dia szerint az Ampere-féle **TF32** az FP32-höz hasonló kitevőtartományt tart meg, miközben az ábrázolt számjegyek pontosságát az FP16-hoz közelíti.

**Kiegészítés:** A nagyobb kitevőtartomány nem ugyanaz, mint a nagyobb pontosság: az előbbi az ábrázolható értékek nagyságrendjéről, az utóbbi a megkülönböztethető közeli értékekről szól. Tensor Core-os számításnál a bemeneti és felhalmozási pontosságot is külön kell vizsgálni.

*Forrás: 06, 57. és 110. oldal.*

### 40. Mi a Turing RT Core szerepe, és miért van gyakran szükség zajszűrésre?

**Válasz:** A sugárkövetésben (*ray tracing*) sugarakat követünk, és azt vizsgáljuk, hol találkoznak a jelenet geometriájával. A Turing RT Core a sugárkövetéshez kapcsolódó számításokat gyorsítja. A dia hibrid megoldásokat is említ, amelyek nem minden képi hatást sok sugárral számolnak.

Ha képpontonként kevés mintából becsüljük a fényviszonyokat, az eredmény zajos lehet; a **denoising** ezt a zajt próbálja csökkenteni. A gyorsító adatstruktúrák memóriát is fogyasztanak, tehát a gyorsabb keresésnek tárolási ára lehet.

*Forrás: 06, 78. és 84–88. oldal. A sugár fogalmának rövid magyarázata kiegészítés.*

### 41. Mit csinálnak a task és mesh shaderek?

**Válasz:** A dián a **task shader** workgroupokban működik, és további mesh shader workgroupokat indíthat; akár egyet sem. A **mesh shader** a geometriai primitívek létrehozásában vesz részt. A cél a geometriai feldolgozás rugalmasabb szervezése.

**Kiegészítés:** Egy primitív például háromszög. A pontosan létrehozható primitívek és kimenetek korlátai API- és hardverfüggők; nem korlátlan számú geometria ingyenes előállításáról van szó.

*Forrás: 06, 91–96. oldal; a motiváló ábrák szövegesen hiányosak.*

### 42. Mi a texture-space shading ötlete?

**Válasz:** A dia szerint a háromszög árnyalásának eredményét egy külön textúrában tároljuk, és bizonyos esetekben később újramintavételezzük, ahelyett hogy a teljes árnyalást ismét kiszámolnánk. Ez hasznos lehet, ha két kép nézete hasonló; példaként a virtuális valóság bal és jobb szemét említi.

**Kiegészítés:** Ez gyorsítótárazási ötlet: ha a nézet vagy a releváns adatok sokat változnak, az eltárolt eredmény nem biztos, hogy megfelelően újrahasználható.

*Forrás: 06, 97–100. oldal.*

### 43. Miben különbözik a dia szerinti Ampere SM-partíció Turingtól az FP32/INT32 műveletekben?

**Válasz:** A bemutatott Turing-partíción külön FP32 és INT32 út szerepel, így megfelelő feltételek mellett lebegőpontos és egész művelet párhuzamosan végezhető. A bemutatott Ampere-partíción az egyik 16-os út FP32-re, a másik FP32-re **vagy** INT32-re használható. Így egy ciklusban a dia szerint vagy 32 FP32 művelet, vagy 16 FP32 és 16 INT32 művelet szolgálható ki.

**Kiegészítés:** A második út választása nem jelenti azt, hogy azon egyszerre 16 FP32 és 16 INT32 is végrehajtható. A számok az adott dián bemutatott felépítésre vonatkoznak, nem minden Ampere chip minden egységére.

*Forrás: 06, 80. és 103–108. oldal.*

### 44. Mit jelent, hogy az Ampere L1/shared erőforrása konfigurálható?

**Válasz:** A dián szereplő SM-ben az L1 cache és a shared memory közös erőforrásból részesül, és a felosztás számítási módban többféle lehet. A diasor példája 64 KB L1 + 64 KB shared, illetve 28 KB L1 + 100 KB shared beállítást is felsorol.

**Kiegészítés:** Több shared memory előnyös lehet, ha a blokk sok adatot használ újra helyben; ugyanakkor a kisebb L1 vagy az egy blokkra jutó nagy foglalás más módon ronthatja a teljesítményt. A megfelelő beállítást mérni kell.

*Forrás: 06, 109. oldal.*

### 45. Mit jelent a strukturált ritkaság gyorsítása?

**Válasz:** A ritka mátrix sok nulla elemet tartalmaz. A **strukturált** ritkaságnál a nullák nem tetszőleges helyen, hanem a hardver által elvárt mintázatban vannak. Ha az adat és a művelet megfelel a támogatott feltételeknek, bizonyos számítások kihagyhatók vagy tömörebben kezelhetők.

**Kiegészítés:** A „sok nulla” önmagában nem garantál gyorsítást, és a strukturálás pontossági következménnyel is járhat. A 06. diasor 113. oldala főként ábra, ezért itt nem állítunk konkrét mintázatot vagy gyorsulási arányt.

*Forrás: 06, 110. és 113. oldal.*

### 46. Mi a PTX és a SASS közötti különbség?

**Válasz:** A **PTX** NVIDIA-s köztes, virtuális utasításkészlet: nem szükségképpen a konkrét chip által közvetlenül végrehajtott gépi kód. A **SASS** a konkrét NVIDIA-architektúrához tartozó, alacsony szintű gépi utasítások elnevezése. A dián a különböző API-kból és köztes nyelvekből a PTX-en át a SASS felé vezető szintek szerepelnek.

**Kiegészítés:** Egy PTX-részletből nem következtethetünk mindig egy az egyben a végső SASS-utasítások számára: a célarchitektúrához történő fordítás további átalakításokat végezhet.

*Forrás: 06, 115. oldal. A PTX és SASS felirata kinyerhető, de jelentésük és az ábrán látható kapcsolatok a szövegből nem ellenőrizhetők.*

### 47. Mi jellemzi a bemutatott Ada SM-et, és miért kell óvatosan kezelni a chipre vonatkozó számokat?

**Válasz:** A diasor az Ada SM-ről 128 CUDA core-t, négy negyedik generációs Tensor Core-t, egy harmadik generációs RT Core-t, valamint konfigurálható L1/shared erőforrást említ. A felsorolt részek különböző feladatokra specializáltak; nem mind ugyanazt a műveletet végzik.

A dián a teljes AD102-specifikáció és a GeForce 4090 neve együtt szerepel. **Pontosítás:** a teljes lapka elméleti egységszámát nem szabad automatikusan a forgalmazott 4090 aktív egységszámával azonosítani: a termék lehet részlegesen aktivált konfiguráció. Hasonlóan, a névleges csúcsszám nem mért alkalmazásteljesítmény.

*Forrás: 06, 123–135. oldal.*

### 48. Mi az opacity micromap és a shader execution reordering célja?

**Válasz:** Az **opacity micromap** a dián a sugárkövetéshez tartozó átlátszóságkezelést gyorsítja: kisebb virtuális háromszögekhez átlátszó, átlátszatlan vagy ismeretlen állapotot tárol. Az ismeretlen esethez további shaderfeldolgozás kellhet; az előre ismert esetekben ez egyes munkákat elkerülhet.

A **SER** (*shader execution reordering*) a sugárkövető shaderek munkájának átrendezésével a hasonló tevékenységeket próbálja közelebb hozni egymáshoz. Ez csökkentheti az eltérő végrehajtási utakból eredő hatékonyságvesztést. Nem ugyanaz, mint a programozó által tetszőleges sorrendben végrehajtott szinkronizáció.

*Forrás: 06, 139–141. és 147–149. oldal.*

### 49. Mit lehet biztosan mondani Hopperről és Blackwellről a jelenlegi diasor alapján?

**Válasz:** A 06. PDF 119–120. oldalán szerepel az „Ada and Hopper” cím, a 150. oldalon Hopper-forrásra hivatkozik; a kinyerhető szöveg azonban ebben a részben főként Adáról szól. A 151. oldalon „Blackwell” cím, a 153. oldalon whitepaper-hivatkozás található, de a kinyerhető szöveg önmagában nem ad részletes Blackwell-architektúraleírást.

Ezért a jelen dokumentum nem állít a képek alapján ki nem olvasható Hopper- vagy Blackwell-részleteket. A hivatkozott külső whitepaperek nem képezik az itt feldolgozott forrásanyagot.

*Forrás: 06, 119–120. és 150–153. oldal.*

---

## IV. Összekötő kérdések a saját beadandóhoz

### 50. Hogyan kapcsolódik a marching squares egy cella / egy szál terve az adatpárhuzamossághoz?

**Válasz:** A magassági rács minden celláján hasonló szabályokat alkalmazunk: a négy sarokmagasságot összevetjük egy szinttel, majd ebből meghatározzuk a lehetséges szakaszokat. Ezért a különböző cellák munkája sok esetben párhuzamosan végezhető.

**Kiegészítés:** A cellák azonban nem feltétlenül ugyanannyi szakaszt adnak, és más-más esetekbe kerülhetnek. Emiatt elágazási divergencia és változó méretű kimenet is felmerülhet. Az, hogy melyik szervezés gyorsabb, mérési kérdés.

*Kapcsolódó forrás: 04, 20. és 32. oldal; a 32. oldal elágazási ábrája a szöveges exportból nem ellenőrizhető; 05, 13. oldal. A marching squares példa saját alkalmazás, nem a diasor példája.*

### 51. Miért lehet hasznos a megosztott memória egy rács feldolgozásakor?

**Válasz:** A szomszédos celláknak közös sarokpontjaik vannak. Ha egy blokk több közeli cellát dolgoz fel, az ezekhez tartozó magasságokat egyszer betöltheti közös munkaterületre, és több szál újra felhasználhatja.

**Kiegészítés – példa:** egy `16 × 16` cellás csempének `17 × 17 = 289` rácspont kell. Ha minden cella külön olvasná a négy sarkát, `16 × 16 × 4 = 1024` logikai sarokolvasás történne. A 289 nem garantált fizikai memóriatranzakciószám: a cache a közös memória nélkül is segíthet. A csempebetöltést és a későbbi olvasást helyes blokkszintű szinkronizációval kell összekötni, a széleken pedig külön figyelni kell a határokra.

*Kapcsolódó forrás: 05, 52–53. oldal; 06, 23. és 109. oldal. A csempézési példa saját alkalmazás.*

### 52. Miért lehet ellentétes hatása a shared memory használatának és a túl sok regiszternek?

**Válasz:** A közös memória csökkentheti az ismétlődő globális olvasásokat. Ugyanakkor minden blokk foglal belőle valamennyit, így túl nagy foglalás mellett kevesebb blokk lehet rezidens. Hasonlóan, a sok szálankénti regiszter kevesebb rezidens warpra korlátozhatja az SM-et. Mindkettő gyengítheti a késleltetés elfedését.

**Kiegészítés:** Nem elég egyetlen számot, például az occupancyt maximalizálni: a memóriaműveleteket, a regiszterigényt és a futásidőt együtt kell mérni.

*Kapcsolódó forrás: 04, 33–40. oldal; a 34–40. oldal ábráinak részletei a szöveges exportból nem ellenőrizhetők; 05, 45–46. és 53. oldal.*

### 53. Mit érdemes mondani a vizsgán, ha egy architektúra adatát nem tudjuk biztosan?

**Válasz:** Először mondjuk el a mechanizmust és az összefüggést, utána különítsük el a biztos példaszámot a generáció minden tagjára vonatkozó állítástól. Például: „egy warp 32 szálas; a feldolgozás tényleges ciklusszáma a végrehajtók szélességétől és a generációtól függ.” Ha csak egy ábra címe áll rendelkezésre, annak részleteit nem célszerű kitalálni.

*Kapcsolódó forrás: 06, 13. és 20–21. oldal; a válasz megfogalmazása tanulási tanács.*
