# Beugrókérdések és kidolgozott válaszok – GPU előtti témák

Az alábbi kérdések a [mintakérdések dokumentumából](GPGPU%20Arch%20Test%20Questions.docx) származnak; a GPU-val foglalkozó külön jegyzet nem része ennek a fájlnak. Az angol kérdések után magyar magyarázat következik. A válaszok az előadásokat követik, de ahol szükséges, példákkal és részletesebb levezetéssel egészülnek ki. Ezek a kiegészítések nem feltétlenül szerepelnek a dián.

**Források:** [EA1-2](../Órai%20anyag/EA%20diák/EA1-2.pdf), [01 – Numbers](../Órai%20anyag/EA%20diák/GPGPU%20Arch%2001%20-%20Numbers.pdf), [02 – Numerics](../Órai%20anyag/EA%20diák/GPGPU%20Arch%2002%20-%20Numerics.pdf), [03 – CPU](../Órai%20anyag/EA%20diák/GPGPU%20Arch%2003%20-%20CPU.pdf). A kérdéseknél megadott diaszámok a jelenlegi PDF-ek 1-től számozott oldalaira vonatkoznak; az eredeti mintakérdések diaszámai néhol eltérnek.

## Bevezető

### 1. Fejtse ki, milyen három alapvető tényező lassíthatja le a számítási folyamatokat!

**Válasz:** A bevezető három fő okot nevez meg:

1. **„A fény túl lassú”:** az információ továbbítása nem azonnali. Egy távoli memóriából érkező adatra a processzornak várnia kell. A vezetékek, a memória működése és más hardveres tényezők tovább növelik a késést. A gyorsítótárak közelebb tartják a gyakran használt adatokat, így mérséklik a problémát.
2. **Véges hardveres erőforrás:** a lapkára csak véges számú tranzisztor – elektronikusan vezérelhető kapcsoló – fér. Terület, fogyasztás, hőtermelés és gyártási korlátok miatt nem lehet tetszőleges számú számolóegységet vagy tetszőlegesen nagy, gyors memóriát építeni.
3. **Rosszul választott algoritmus vagy adatszerkezet:** egy program a szükségesnél több műveletet végezhet, feleslegesen mozgathat adatot, vagy összevissza olvashatja a memóriát. Ezek szoftveres döntések, ezért a programozó javíthat rajtuk.

Például egy lista elemének ismételt, teljes listán végzett keresése sokkal több munkát jelenthet, mint egy megfelelő keresési adatszerkezet használata. A hardver gyorsítása önmagában nem szünteti meg a rossz algoritmus többletmunkáját.

### 2. Párhuzamosítási technikák a processzoron belül: Magyarázza el a futószalag (pipeline) elvét és az utasítások életútjának fázisait ! Definiálja a késleltetés (latency) és az áteresztőképesség (throughput) fogalmát, és mutassa be, hogyan segíti a futószalag az utóbbi növelését.

**Válasz:** A **géputasítás** a processzornak szóló elemi parancs, például két szám összeadása. A **futószalag** az utasítás feldolgozását szakaszokra bontja. Amíg egy utasítás egy későbbi szakaszban van, egy másik már dolgozhat egy korábbiban.

Az oktatási, egyszerűsített modell öt szakasza:

1. **Fetch – beolvasás:** a processzor beolvassa a következő utasítást.
2. **Decode – értelmezés:** megállapítja, milyen műveletet és milyen adatokon kell elvégezni; az adatokat szükség szerint kiolvassa a regiszterekből. A **regiszter** a processzoron belüli kis, gyors tároló.
3. **Execute – végrehajtás:** egy végrehajtó egység elvégzi a műveletet; például az **ALU**, az aritmetikai-logikai egység összead.
4. **Memory access – memóriaelérés:** ha az utasítás igényli, adatot olvas vagy ír a memóriában.
5. **Write-back – visszaírás:** ha szükséges, az eredmény regiszterbe kerül.

Nem minden utasítás használ minden szakaszt ugyanúgy; a valódi processzorok felépítése összetettebb is lehet.

**Latency:** egy adott utasítás indulása és befejezése között eltelt idő, például 5 órajelciklus. Egy **ciklus** az egyszerűsített modell egy időlépése.

**Throughput:** időegységenként hány utasítás fejeződik be, például 1 utasítás/ciklus. Nem az adott pillanatban folyamatban lévő utasítások száma.

Példa: legyen 5 szakasz, szakaszonként 1 ciklussal. Az első utasítás az ötödik ciklus **végén** készül el. Ha minden ciklusban indítható egy új, akkor utána ideális esetben minden további ciklus végén elkészül egy másik: a latency továbbra is 5 ciklus, de a tartós throughput 1 utasítás/ciklus. Futószalag nélkül, ha csak az előző befejezése után indulhat új utasítás, a throughput 1/5 utasítás/ciklus. Függőségek és várakozások a valóságban ronthatják a tempót.

### 3. Részletezze a SISD, MIMD, MISD és SIMD architektúrák közötti különbségeket! Hozzon példát arra, melyik kategóriába tartoznak a többszálas CPU-k és melyikbe a modern GPU-k, valamint magyarázza el a MISD architektúra speciális felhasználási területét!

**Válasz:** A felosztás azt nézi, hogy hány **utasításfolyam** és hány **adatfolyam** van. Utasításfolyamnak egymást követő utasítások sorozatát, adatfolyamnak a feldolgozott adatok sorozatát nevezzük.

| Típus | Jelentés | Egyszerű példa |
|---|---|---|
| **SISD** | Egy utasításfolyam, egy adatfolyam | Egyetlen hagyományos, soros program egymás után dolgoz fel adatokat. |
| **SIMD** | Egy utasításfolyam, több adatfolyam | Ugyanazt az összeadást egyszerre több számpáron végezzük. |
| **MIMD** | Több utasításfolyam, több adatfolyam | Több CPU-mag egymástól különböző feladatokat futtat külön adatokon. |
| **MISD** | Több utasításfolyam, egy adatfolyam | Többféle feldolgozás vizsgálja ugyanazt a bemeneti adatfolyamot. |

A több magon külön programrészeket futtató CPU **MIMD**. A modern GPU sok szálon hasonló utasításokat hajt végre, így **SIMD-jellegű**; pontosabban gyakran **SIMT**-nek nevezik a modelljét: a programozó külön szálakat lát, de a hardver szálcsoportokat együtt ütemez. Eltérő elágazások esetén a csoportnak több ágat külön kell végrehajtania.

A **MISD** ritka. Gyakran felhozott felhasználás a hibatűrés: ugyanazt a bemenetet több, különböző módszert megvalósító egység vizsgálja, eredményeik összevethetők, így egyes hibák észlelhetők. Ez szemléltető példa, nem minden redundáns rendszer tiszta MISD.

### 4. Ismertesse a memóriatípusok közötti különbségeket a késleltetés (latency) és az adatátvitel sebessége szempontjából ! Magyarázza el, miért kritikus a programozó számára a „data locality” elve, és hogyan befolyásolják az indirekciók (pl. mutatók használata) a cache-előrejelzők hatékonyságát!

**Válasz:** A **késleltetés** azt méri, mennyi idő telik el egy adat kérésétől a megérkezéséig. A **sávszélesség**, más néven adatátviteli sebesség azt mutatja, mennyi adat továbbítható időegységenként, például GB/s-ban. Nagy sávszélesség mellett is lehet nagy a késleltetés.

| Tároló | Szerep és jellemző viszony |
|---|---|
| **Regiszter** | Nagyon kis kapacitású tároló a processzorban; az utasítások nagyon gyorsan használják. |
| **Cache / gyorsítótár** | A processzorhoz közeli kis, gyors memória, amely gyakran használt adatok másolatát tartja. Több szintje lehet: L1 általában kisebb és gyorsabb, L3 nagyobb és lassabb. |
| **RAM** | Nagyobb főmemória, de egy adat elérése általában lassabb a cache-nél. |
| **SSD, HDD** | Tartós háttértárak: nagy kapacitásúak, de hozzáférési késleltetésük sokkal nagyobb, mint a RAM-é; a HDD mozgó alkatrészei miatt tipikusan az SSD-nél is lassabb. |

Az [EA1-2 táblázata](../Órai%20anyag/EA%20diák/EA1-2.pdf) hozzávetőleges szemléltető adatokat ad; ezek nem általános, mai gépekre garantált mérések. A cache-adatút sávszélessége és a memória késleltetése hardver- és terhelésfüggő.

**Adatlokalitás:** érdemes olyan adatokat egymáshoz közel tárolni és időben közel használni, amelyekre együtt vagy ismételten szükség van. A **térbeli lokalitás** a közeli címek használata; az **időbeli lokalitás** ugyanazon adat újbóli használata. A cache nem csak egyetlen bájtot, hanem egy nagyobb **cache-sort** hoz be; egy 64 bájtos sor például 16 darab, egyenként 4 bájtos `float` értéket foghat át. Egy tömb egymás utáni bejárásakor ezért egy betöltés több következő olvasást is kiszolgálhat.

**Indirekció:** egy mutató egy másik adat címét tárolja; először ezt a címet kell megismerni, hogy a következő adatot elérhessük. Egy láncolt listában a következő elem címe gyakran csak az aktuális elem beolvasása után ismert. Az elemek távol is lehetnek egymástól, ezért több cache-hiány keletkezhet, és a hardveres **előbetöltő** nehezebben találja ki, mit hozzon be előre. Nem a mutató önmagában lassú: egy tömböt mutatón keresztül is végig lehet járni jó lokalitással.

## Numbers – számábrázolás

### 5. Given a bitstring representing a 32 bit IEEE 754 single precision floating point number, what are the four possible entities it encodes? (01 – Numbers, 89. és 93–97. dia; short explanation as to what these entities are)

**Válasz:** Az IEEE 754 **binary32** 1 előjelbitből, 8 kitevőbitből és 23 törtbitből áll. A négy fő kategória:

| Kitevőmező | Törtmező | Kategória |
|---|---|---|
| `00000000` | 0 | **Nulla**, külön +0 és −0 előjellel |
| `00000000` | nem nulla | **Szubnormális szám**, nagyon kicsi, nullához közeli nem nulla érték |
| 1–254 | bármilyen | **Normális véges szám** |
| `11111111` | 0 | **+∞ vagy −∞** |
| `11111111` | nem nulla | **NaN** (*not a number*), például érvénytelen művelet eredménye |

Az utolsó két sort együtt „végtelen és NaN” speciális értékekként szokás említeni; ha a négy kategóriát **normális, szubnormális, végtelen, NaN** formában soroljuk fel, a nullát a szubnormálisokkal közös nulla-kitevős esetként külön kell jelezni. A nullát nem szabad nem nulla szubnormálisnak nevezni.

Normális esetben az érték `(-1)^s × (1.f)₂ × 2^(E−127)`. Itt `s` az előjelbit, `E` a tárolt kitevő egész értéke, `f` a törtbitek; a kezdő `1` nincs külön eltárolva. Az `E=0` és `E=255` különleges esetek, ezért ez a képlet azokra nem alkalmazható.

### 6. Why does IEEE 754 use a biased exponent instead of a two’s-complement exponent, and what practical advantage does that give when comparing floating-point numbers? (01 – Numbers, 41. és 45–46. dia)

**Válasz:** A kitevő lehet negatív is. A binary32 nem előjeles kettes komplemenssel tárolja, hanem egy állandó, a **bias** hozzáadásával: `E = valódi kitevő + 127`. Például a −1 kitevőből 126, a 0-ból 127, az 1-ből 128 lesz.

Az eltolás megtartja a sorrendet: kisebb valódi kitevőhöz kisebb tárolt kitevő tartozik. Ez megkönnyíti az összehasonlítást, hiszen azonos előjelű **pozitív**, nem NaN értékeknél az egymás mellé helyezett kitevő- és törtbitek előjel nélküli egész számként is a nagyságrendet követik. Kettes komplemensnél a negatív kitevők legfelső bitje 1 lenne, ezért az előjel nélküli bitsorrend nem ilyen egyszerű.

**Fontos korlát:** negatív értékeknél a nagyságrend fordított; a +0 és −0 számszerűen egyenlő, bár a bitmintájuk eltér; a NaN pedig nem rendezhető szokásos összehasonlítással. Ezért tetszőleges floatok nyers egész összehasonlítása nem mindig helyes.

### 7. What is the machine epsilon and how does it relate to the ULP? (01 – Numbers, 69–82. dia)

**Válasz:** A **gépi epszilon** szokásos definíció szerint az 1-nél nagyobb legközelebbi ábrázolható szám és az 1 különbsége. Binary32-ben 23 törtbit van, ezért ez `ε = 2⁻²³ ≈ 1,192 × 10⁻⁷`.

Az **ULP** (*unit in the last place*) az adott nagyságrendben az utolsó számjegyhelynek megfelelő lépésköz. Az 1 és 2 közötti binary32 normális számok távolsága `2⁻²³`, tehát ott az ULP megegyezik ε-nal. A 2 és 4 közötti tartományban a lépésköz `2⁻²²`, vagyis kétszer ekkora. Kettes hatványoknál a bal és jobb oldali szomszéd távolsága eltérhet, ezért meg kell mondani, melyik irányt értjük.

A **unit roundoff**, `u`, a legközelebbi számra kerekítés szokásos relatív hibakorlátja: binary32 esetén `u = 2⁻²⁴ = ε/2`. A két fogalmat néha más névvel jelölik, ezért mindig tisztázni kell a definíciót. A dián szereplő „legkisebb szám, amelyet 1-hez adva nagyobbat kapunk” megfogalmazás kerekítés esetén önmagában pontatlan; a szomszédok különbsége egyértelműbb.

### 8. You have to reverse engineer the mantissa bit count of an unknown floating point format. You do know that the system follows IEEE 754 rules. What you notice is that if you try to add 1 to 32768, you get 32768 back. What does this mean? (01 – Numbers, 58–68. és 77–82. dia)

**Válasz:** `32768 = 2¹⁵`. A megfigyelés azt jelenti, hogy a kerekített összeg nem változott: az 1 túl kicsi az adott nagyságrend felbontásához képest, vagy éppen félúton van két ábrázolható érték között.

Tegyük fel, hogy a formátum kettes alapú, a 32768 pontosan ábrázolható normális szám, `m` tárolt törtbitje van, és a kerekítés a legközelebbi értékre, döntetlennél párosra történik. Ekkor a 32768 feletti lépésköz `2^(15−m)`. Az IEEE 754 más számrendszerű formátumokat is definiál, ezért ezek a feltételezések fontosak.

- Ha `m = 14`, a lépésköz 2: a következő szám 32770. A 32769 pontosan félúton van, és a párosra kerekítés itt 32768-at ad.
- Ha `m < 14`, a lépésköz még nagyobb, így az 1 hozzáadása szintén eltűnhet.
- Ha `m ≥ 15`, a 32769 pontosan ábrázolható, ezért az összeadás nem adhat 32768-at a fenti feltételek mellett.

**Következtetés:** ebből az egy mérésből csak `m ≤ 14` következik, a pontos bitszám nem. A 14-hez további információ kell, például hogy a lépésköz tényleg 2, vagy hogy ez az első megfelelő kettes hatvány, ahol az 1 hozzáadása eltűnik. Más kerekítési mód más következtetésre vezethet. A teljes pontosság normális számnál a rejtett kezdő 1 miatt `m+1` bit.

### 9. Why does IEEE 754 reserve special encodings for infinities and NaNs, and how should that change the way you think the result of arithmetic operations, such as 0*x? (01 – Numbers, 93–98. dia)

**Válasz:** A speciális bitminták lehetővé teszik, hogy a számítás az adott formátumban nem szokásos eredményeket is jelölje és továbbvigye.

- **Végtelen:** például véges pozitív szám 0-val osztása vagy túlcsordulás eredményezheti. Nem ugyanaz, mint egy nagyon nagy véges szám.
- **NaN:** érvénytelen vagy meghatározatlan művelet jelzése, például `0/0`, `∞−∞` vagy `0×∞`.

Ezért az iskolai algebrai azonosságokat nem alkalmazhatjuk feltétel nélkül: véges `x` esetén `0*x` előjeles nulla, viszont `0*∞` és `0*NaN` eredménye NaN. NaN esetén az `x == x` is hamis. Fordítói gyorsítási kapcsolók módosíthatják, hogy a fordító milyen speciális értékeket feltételez.

### 10. What is the function of subnormal/denormal numbers? (01 – Numbers, 89–90. dia)

**Válasz:** A normális lebegőpontos számoknál a számjegyek elején egy rejtett 1 áll. Emiatt van egy legkisebb pozitív normális érték, binary32-ben `2⁻¹²⁶`. Enélkül a nulla és e szám között nem lenne nem nulla ábrázolható érték.

A **szubnormális** vagy **denormális** értékek ezt a rést töltik ki: a kitevőmező nulla, a kezdő számjegy 0, az effektív kitevő `−126`. Az érték `(-1)^s × (0.f)₂ × 2⁻¹²⁶`. A legkisebb pozitív szubnormális binary32-ben `2⁻¹⁴⁹`.

A nyereség a **fokozatos alulcsordulás**: egy egyre kisebb érték nem ugrik azonnal nullára, hanem még több apró nem nulla értéken haladhat át. Ugyanakkor a relatív pontosság csökken. Egyes hardvereken vagy beállításokkal a szubnormálisokat nullára kerekíthetik (*flush to zero*), ami gyorsíthat, de megváltoztatja az eredményt.

## Numerics – numerikus számítások

### 11. What is Higham’s model of forward error analysis? (slides 46-53)

**Válasz:** A **forward error**, azaz előreirányuló hiba az eltérés a kiszámított és a matematikailag pontos eredmény között. Ha a pontos eredmény `y`, a gépi eredmény `ŷ`, akkor az abszolút hiba `|ŷ−y|`; ha `y ≠ 0`, a relatív hiba `|ŷ−y|/|y|`.

Higham gyakran használt lebegőpontos modelljében egy alapműveletre:

```text
fl(x op y) = (x op y)(1 + δ),    |δ| ≤ u
```

Itt `fl` a kerekített gépi eredmény, `op` például összeadás vagy szorzás, `u` a unit roundoff. Az eredményes használathoz feltesszük, hogy a művelet érvényes, nincs túlcsordulás, és az eredményre alkalmazható ez a relatív modell; alulcsordulásnál külön kezelés vagy abszolút hibakorlát szükséges. A bemeneteket itt már pontosan ábrázolt gépi értéknek tekintjük.

Például `fl(a*b)` helyére `ab(1+δ₁)` írható. Több egymást követő kerekítést `(1+δ₁)…(1+δₙ) = 1+θₙ` alakba tömörítünk. Ha `nu < 1`, akkor `|θₙ| ≤ γₙ = nu/(1−nu)`, ami kis `u` mellett közel `nu`. Ezután a kiszámított képletből kivonjuk a pontos eredményt, és az abszolút értékeket felülről becsüljük.

Különösen fontos a **kioltás**: ha két közel azonos értéket vonunk ki, a pontos eredmény nagyon kicsi lehet, ezért a korábbi kis abszolút hibák az eredményhez képest nagy relatív hibát adhatnak.

### 12. Derive the forward error of {LerpDirect, LerpDirectFMA, LerpSubFMA, LerpTwoFMA}! (we did it on the whiteboard - also can be found in Section 4.1 of this paper)

**Válasz:** A kérdésben hivatkozott forrás a [Register-Efficient Linear-Time Evaluation in the Bernstein Basis, 4.1. szakasz](https://doi.org/10.1111/cgf.70403). Az alábbi részletes levezetés a hibamodell alkalmazását mutatja; a szöveges diaexportból a képletek jelentős része hiányzik.

**Előkészítés:** a lineáris interpoláció két szám közötti súlyozás:

```text
L = (1−t)a + tb
```

Például `a=10`, `b=20`, `t=0,25` esetén `L=12,5`. A szokásos interpolációban `0 ≤ t ≤ 1`. `fl` egy kerekítést jelent; `fma(x,y,z)` az `x*y+z` kifejezést **egyetlen végső kerekítéssel** számolja. Az alábbi hibakorlátokhoz véges, pontosan ábrázolt bemeneteket, szabályos legközelebbi kerekítést, túlcsordulásmentes műveleteket és a relatív hibamodell alkalmazhatóságát feltételezzük. `|δᵢ| ≤ u`, `γₙ = nu/(1−nu)`, `nu<1`.

#### LerpDirect

```text
s = fl(1−t)
p = fl(a*s)
q = fl(t*b)
r = fl(p+q)
```

A külön kerekítéseket beírva:

```text
r = a(1−t)(1+δ₁)(1+δ₂)(1+δ₄)
  + tb(1+δ₃)(1+δ₄)
```

Az első tagot három, a másodikat két hibaszorzó érinti. A pontos `L` kivonása és az abszolút érték becslése:

```text
|r−L| ≤ γ₃ |a(1−t)| + γ₂ |tb|
       ≤ γ₃ (|a(1−t)| + |tb|).
```

#### LerpDirectFMA

```text
s = fl(1−t)
q = fl(t*b)
r = fma(a,s,q)
```

Az utolsó szorzás és összeadás együtt kerekítődik:

```text
r = [a(1−t)(1+δ₁) + tb(1+δ₂)](1+δ₃)
|r−L| ≤ γ₂ (|a(1−t)| + |tb|).
```

Itt összesen három kerekítés van, de bármelyik tag útján legfeljebb kettő.

#### LerpSubFMA

A matematikai átalakítás `L = a+t(b−a)`. Előbb a különbséget kerekítjük, majd FMA-val folytatjuk:

```text
d = fl(b−a)
r = fma(d,t,a)
r = [a + t(b−a)(1+δ₁)](1+δ₂)
  = L(1+δ₂) + t(b−a)δ₁(1+δ₂)
```

Így egy közvetlen, általánosan leolvasható abszolút korlát:

```text
|r−L| ≤ u|L| + u(1+u)|t(b−a)|.
```

A részletesebb, a bemeneti tagokat követő becslés a tanulmányban szerepel. Ez az alak kockázatos lehet: `b−a` túlcsordulhat akkor is, ha a végeredmény véges volna; a különbség kerekítése miatt `t=1` esetén sem mindig pontosan `b` az eredmény. Például binary32-ben `a=−1`, `b=2⁻²⁴`, `t=1` esetén a kerekített `b−a` éppen 1, így az eredmény 0 `b` helyett.

#### LerpTwoFMA

```text
p = fma(a,−t,a)      // a(1−t), egy kerekítéssel
r = fma(b,t,p)       // tb+p, egy kerekítéssel
```

Ezért:

```text
p = a(1−t)(1+δ₁)
r = [tb + a(1−t)(1+δ₁)](1+δ₂)
|r−L| ≤ γ₂ |a(1−t)| + u |tb|
       ≤ γ₂ (|a(1−t)| + |tb|).
```

Két FMA, összesen két kerekítés. A fenti feltételek mellett `t=0` és `t=1` esetén a végpontokat pontosan adja vissza. A pontos eredményhez képesti relatív hibát `|L|`-lel osztjuk, ha `L≠0`. Ha `L` közel nulla, még egy kis abszolút hibához is nagy relatív hiba tartozhat; ha `L=0`, ez a relatív hányados nem értelmezhető. Egy jobb elméleti korlát nem garantálja, hogy minden egyes konkrét bemeneten kisebb lesz a hiba.

### 13. What are the numerical semantics of GCC’s fast-math compiler option? (02 – Numerics, 36–41. dia)

**Válasz:** A GCC `-ffast-math` több optimalizációs feltételezést kapcsol be. Gyorsabb kódot tehet lehetővé, de cserébe nem kell mindenütt megőriznie a szigorú IEEE-viselkedést.

- **Átcsoportosítás:** a fordító például `(a+b)+c` helyett `a+(b+c)` alakot használhat, pedig a kerekítés miatt a két eredmény eltérhet. Ez segíthet a párhuzamosításon, de tönkreteheti a kerekítés sorrendjére épülő algoritmusokat.
- **Véges bemenetek/eredmények feltételezése:** az optimalizáló feltételezheti, hogy nincs NaN vagy végtelen. Így például NaN-ellenőrzés is eltűnhet.
- **Előjeles nulla figyelmen kívül hagyása:** a +0 és −0 különbségére támaszkodó kód eredménye megváltozhat.
- **Reciprok használata:** osztás helyett használható szorzás reciprokértékkel, amely másképp kerekíthet.
- **Kivétel- és kerekítésimód-feltételezések:** az optimalizáló kevésbé veszi figyelembe a futás közben változó kerekítési módot és egyes lebegőpontos kivételeket; a `math` függvények `errno`-kezelésével sem kell ugyanúgy számolnia.

A dián a szubnormálisok nullára állítása is szerepel: ez a **célarchitektúrától, fordítástól és futtatási beállításoktól is függ**, nem szabad minden GCC-környezetre automatikusan kijelenteni. A pontos bekapcsolt opciók fordítóverziótól és célgéptől függenek. Használat előtt mérni kell a sebességet **és** ellenőrizni a numerikus hibát.

## CPU – architektúra és teljesítmény

### 14. Why are heap allocations often avoided in performance-critical code? (slide 58)

**Válasz:** A **heap** olyan memóriaterület, amelyből a program futás közben kérhet és később felszabadíthat változó élettartamú memóriát, például `malloc` vagy `new` segítségével.

Egy foglalásnak és felszabadításnak többletköltsége van: a memóriaelosztónak nyilván kell tartania a szabad területeket, és több szál esetén össze is kell hangolnia a hozzáféréseket. Néha az operációs rendszertől is új memóriát kell kérnie, vagy lapokat kell ténylegesen lefoglalni. **Nem minden `malloc`/`new` jelent külön rendszerhívást:** a foglaló gyakran már rendelkezésére álló memóriából szolgál ki.

A sok apró foglalás széttöredezett elhelyezéshez és gyengébb cache-lokalitáshoz is vezethet. Időkritikus ciklusban ezért gyakran előre foglalnak, újrahasznosítanak memóriát, vagy összefüggő tömböt választanak. Nem a heap minden használata rossz: a lényeg a mért költség és a megfelelő élettartam.

### 15. Why can two structs with the same fields but different member order have different real-world performance? (slides 59-74)

**Válasz:** Az **igazítás** (*alignment*) miatt bizonyos típusok címe jellemzően meghatározott szám többszöröse kell legyen. A fordító szükség esetén üres helyet, **paddinget** tesz a mezők közé vagy a struktúra végére.

Példa: tegyük fel, hogy a `char` 1 bájtos, az `int` 4 bájtos, és az `int` 4 bájtra igazított:

```c
struct A { char x; int y; char z; }; // például 12 bájt
struct B { int y; char x; char z; }; // például 8 bájt
```

`A` esetén 3 bájt padding kerülhet `x` és `y` közé, majd 3 a végére; `B` esetén csak 2 a végére. A pontos méret platformtól és fordítótól függ; a `sizeof` megmutatja.

Sok struktúrából álló tömbben a kisebb méret azt jelentheti, hogy több elem fér egy cache-sorba, kevesebb adatot kell mozgatni, és kevesebb cache-hiány keletkezik. Az is számít, mely mezőket használjuk együtt: a gyakran együtt olvasott mezők közelsége segíthet. A teljesítményt mérni kell; a mesterségesen kikényszerített tömörítés igazítatlan hozzáférést és hordozhatósági problémát is okozhat.

### 16. Why are sequential memory accesses usually faster than scattered ones? (slides 79-85)

**Válasz:** **Szekvenciális** hozzáféréskor egymás melletti címeket olvasunk, például `a[0], a[1], a[2]…`; **szórt** hozzáféréskor egymástól távoli címeket.

Az adat a memóriából cache-soronként érkezik. Ha egy 64 bájtos sorba 16 darab 4 bájtos tömbelem fér, akkor egy sor beolvasása az első elem után további 15 közeli elemet is elérhetővé tehet. A kiszámítható sorrendet az előbetöltő is felismerheti, így a következő sor korábban érkezhet meg. A címfordítás gyorsítótára, a **TLB** is jobban kihasználható, ha kevesebb memórialapot érintünk.

Szórt olvasáskor sok cache-sorból lehet szükség mindössze egyetlen értékre; a helyüket gyakran nehezebb előre megjósolni. Ezért több adatmozgatás és várakozás keletkezhet. A „rendszerint” fontos: a pontos különbség függ a hozzáférési mintától, cache-mérettől és hardvertől.

### 17. How do the mechanisms that improve CPU throughput also create their own failure modes? (slides 24-34, 98-102)

**Válasz:** A processzor több munkát próbál egyszerre folyamatban tartani. Ez növeli az áteresztőképességet, de a többletmunka csak akkor hasznos, ha a szükséges adatok és előrejelzések rendelkezésre állnak.

1. **Futószalag és adatfüggőség:** ha a második utasítás az első eredményét igényli, még nem kezdheti el az adott lépést. A futószalagon üres időrés, **stall** vagy buborék keletkezhet. Például `x=a+b`, majd `y=x*2` esetén a második műveletnek kell az `x`.
2. **Több végrehajtó egység és sorrenden kívüli végrehajtás:** a CPU független utasításokkal kitöltheti a várakozást, de ha túl kevés független munka van, vagy fogynak a belső erőforrások, ezek az egységek üresen állnak. Az eredménynek továbbra is meg kell felelnie a program helyes viselkedésének.
3. **Elágazás-előrejelzés és spekuláció:** a CPU megtippeli egy `if` eredményét, és előre elkezdi a várható ág feldolgozását. Hibás tippnél az abból származó utasítások eredményét el kell vetni, és a helyes ágat kell folytatni: ez időveszteség.
4. **Cache és előbetöltés:** találatnál gyorsít, de nem találatkor várni kell a távolabbi memóriára; rossz előbetöltés felesleges adatforgalmat és kiszorítást okozhat.

A spekulatív végrehajtás egyes processzorokon biztonsági mellékhatással is járhat: egy elvetett művelet nyoma például a cache állapotán át közvetve megfigyelhető lehet. Ez eltér a sima teljesítményveszteségtől.

### 18. Why is the following piece of code slow? int slow( int * a, int * b)

```c
int slow( int * a, int * b)
{
   *a = 5;
   *b = 7;
   return *a + *b;
}
```

(slides 106-108)

**Válasz:** A mutatók **aliasolhatnak**: lehetséges, hogy `a` és `b` ugyanarra a memóriacímre mutat.

- Ha külön `int` objektumokra mutatnak: az eredmény `5+7 = 12`.
- Ha ugyanarra az objektumra mutatnak: a második írás felülírja az 5-öt 7-tel, így az eredmény `7+7 = 14`.

Ezért a fordító nem helyettesítheti feltétel nélkül a teljes függvényt `return 12`-vel. Az első érték az írások után attól függ, volt-e átfedés. A függőség korlátozhatja az optimalizálást; memória-visszaolvasás és az írás utáni olvasás is okozhat várakozást.

**Pontosítás a diához:** nem törvényszerű, hogy mindkét értéket újra be kell olvasni: a `*b` értéke az írás után 7-ként ismert, és az optimalizáló a platformtól, fordítótól és környezettől függően többféle helyes gépi kódot állíthat elő. Az sem biztos, hogy minden ilyen kód lassú vagy hogy mindig konkrét számú ciklusnyi késés jelentkezik. Ha külön objektumokat a program valóban garantálni tud, ezt megfelelő nyelvi/fordítói eszközzel jelezheti, de hamis nem-aliasolási ígéret hibás viselkedést okozhat.
