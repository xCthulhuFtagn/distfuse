# Иллюстрации к `combination_promo.ipynb`

Забавные картинки к каждому методу: милые плоские иллюстрации с животными-персонажами, как в техотчётах AI-лаб.
У всех картинок одна тема. Для каждой сцены здесь есть:
- **аналогия** — текст для ноутбука;
- **что на картинке** — описание композиции;
- **prompt** — английский текст для генератора;
- **подпись** — одна строка под картинкой.

## Тема: студия «Фьюз» сортирует демо-кассеты

Звукозаписывающая студия зверей получила гору демо-кассет. Надо разложить их по песням, а бренчание выкинуть.
Временной ряд — это запись, поэтому почти все искажения переводятся буквально:

| В ноутбуке | В студии |
|---|---|
| объект, временной ряд | кассета с записью |
| канал | дорожка инструмента (гитара, барабаны, бас) |
| форма сигнала | мелодия |
| вариант | аранжировка: та же мелодия, но украшения и события сдвинуты (на четверть цикла) |
| класс = форма + вариант | песня в конкретной аранжировке |
| масштаб ×0.1…10 | запись тихая или громкая |
| jitter до ±10 отсчётов | музыкант вступил на несколько долей раньше или позже |
| спайки | треск |
| мёртвые зоны | пропадал микрофон |
| тренд | громкость плавно уезжает |
| фон | бренчание: звучит почти как музыка, но это не песня |
| класс k ≥ 0 | стопка песни на стеллаже |
| −1 «это фон» | корзина «не песня» |
| −2 «не знаю» | полка «не знаю»: это песня, но непонятно какая |

Эти три места — стопки, корзина и полка — одинаковы во всех сценах.

### Персонажи

- **Фьюз**, капибара-звукорежиссёр в больших синих наушниках. Это DistFuse: ведёт сортировку.
- **Спир**, ёжик с двумя длинными нотными лентами. Это Spearman.
- **Скат**, енот с маленьким эквалайзером из цветных столбиков. Это scattering.
- **Орди**, воробей с карандашом и блокнотом стрелочек ↗↘. Это ordinal patterns.
- **Три совы-судьи**, у каждой своя табличка для оценок. Это ECDF-ранги.
- **Кот-продюсер**, серый, с лупой и короткой линейкой. Это stage 2 и сдвиг.
- **Эксперты по дорожкам**: лиса с гитарой, медведь с барабанными палочками, кролик с бас-гитарой. Это каналы,
  DistLabelFuse и правило фона.
- **Пингвин-ревизор** с планшетом и запечатанным конвертом ответов. Это метрики: истинные метки появляются только у
  него.
- **Кассеты-человечки** с волнистой линией на этикетке. У каждой песни свой цвет. Кассеты с бренчанием серые,
  мятые и ворчливые, на этикетке у них каракули.

### Стиль (добавлять к каждому prompt)

> Cute flat vector illustration in the style of a whimsical AI tech-report figure. Pastel palette built around
> soft blue #2a78d6, warm orange #eb6834, mint green #1baf7a, mustard yellow #eda100 and lavender #7b4bc4 on a
> clean white background. Rounded shapes, soft outlines, gentle shadows, chibi animal characters with big
> expressive eyes, cozy recording-studio props, tidy composition with generous white space. Aspect ratio 16:9.
> No text, no letters, no numbers, no logos; cassette labels show tiny squiggly waveforms instead of words.

**Советы.**
- Сначала сгенерируйте сцену 00 со всеми персонажами. Потом подавайте её как образец персонажей (reference image,
  `--cref` или image-to-image), тогда герои будут одинаковыми на всех картинках.
- Надписи генераторы портят, поэтому в prompt их нет. Всё, что нужно назвать, — в подписи под картинкой.
- Цвета совпадают с графиками ноутбука, чтобы картинки и графики выглядели как одна система.
- Файлы: `illustrations/NN_имя.png`, номера как ниже. Тогда вставка в ноутбук механическая.

---

## 00. Персонажи (образец для остальных сцен)

**Что на картинке.** Все герои в ряд на белом фоне, как лист персонажей.

**Prompt.**
> Character sheet for a cozy animal recording studio, all characters standing in a neat row on white: a calm
> chubby capybara sound engineer wearing big blue headphones; a small hedgehog holding two long strips of sheet
> music; a raccoon with a tiny equalizer panel of colorful vertical bars; a sparrow with a pencil and a notepad of
> little up and down arrows; three owl judges, each holding a differently shaped score paddle; a meticulous grey cat
> producer with a magnifying glass and a short ruler; a fox with a guitar, a bear with drumsticks, a rabbit with a
> bass guitar; a penguin with a clipboard and a sealed envelope; several cute cassette-tape characters with faces in
> blue, orange, green, yellow and lavender, plus two grumpy grey crumpled cassettes with scribbles on their labels.

---

## 01. Обзор: конвейер студии (обзор, схема конвейера)

**Аналогия.** Студия получила гору демо-кассет, и Фьюз сортирует их в два прохода.
- **Первый проход (stage 1).** Фьюз грубо раскладывает кассеты по мелодиям и выкидывает бренчание в корзину. Чтобы
  решить, какие кассеты похожи, он слушает мнения помощников: ежа, енота и воробья.
- **Второй проход (stage 2).** Кот-продюсер берёт каждую стопку одной мелодии и делит её на аранжировки.

**В коде это:** stage 1 — сумма ECDF-рангов компонент канала и HDBSCAN; stage 2 — Spearman внутри каждой группы.

**Что на картинке.** Слева гора кассет. Конвейер ведёт к столу Фьюза, у стола стоят ёжик, енот и воробей. Дальше
стопки на стеллаже и корзина с серыми кассетами. Справа стол кота: одна стопка делится на четыре маленьких.

**Prompt.**
> A cheerful assembly line in a cozy animal recording studio, read left to right: a big mountain of colorful
> cassette-tape characters pours onto a conveyor belt; the conveyor reaches the desk of a calm capybara sound
> engineer in big blue headphones, helped by a hedgehog holding sheet-music strips, a raccoon with a small equalizer
> and a sparrow with a notepad of arrows; next, cassettes stand in neat color-coded piles on a shelf while grumpy
> grey crumpled cassettes drop into a bin; at the far right a grey cat producer with a magnifying glass splits one
> pile into four smaller piles.

**Подпись.** Студия «Фьюз»: грубая сортировка по мелодиям (stage 1), затем деление на аранжировки (stage 2).

---

## 02. Данные: кассеты, искажения, бренчание (раздел 2.1)

**Аналогия.**
- Каждая кассета — запись одной из пяти мелодий в одной из четырёх аранжировок. Аранжировки одной мелодии
  отличаются тем, куда падают украшения и когда случаются события. Они похожи, и это главная трудность.
- Записи сделаны криво:
  - одна тихая, другая оглушает;
  - кто-то вступил на несколько долей позже;
  - местами треск;
  - местами пропадал микрофон;
  - громкость плавно уезжает.
- Часть кассет — бренчание. Оно звучит почти как музыка, но это не песня.

**В коде это:** класс = (форма, вариант), искажения — в функции `noisy`, фон — y = −1 (функция `background`).

**Что на картинке.** Гора кассет и вокруг неё «облачка» с примерами:
- тихая кассета с крошечной волной;
- громкая кассета с огромной волной;
- маленький бегун, опаздывающий к старту;
- кассета, из которой летят искры треска;
- кассета с провалом тишины и спящей иконкой;
- рядом ворчливые серые кассеты с каракулями.

**Prompt.**
> A huge pile of cute cassette-tape characters in a cozy studio, surrounded by small round thought-bubble vignettes:
> one cassette whispering with a tiny waveform, one shouting with a giant waveform, a tiny runner arriving late to a
> starting line, a cassette crackling with little sparks, a cassette with a flat silent gap and a sleeping icon;
> next to the pile a few grumpy grey crumpled cassettes with chaotic scribble labels sit apart.

**Подпись.** 5 мелодий × 4 аранжировки, кривые записи и бренчание без песни.

---

## 03. Дорожки: shared и distractor (раздел 2.1, многоканальные наборы)

**Аналогия.** На многодорожечной кассете у каждого инструмента своя дорожка (гитара, барабаны, бас) — это каналы.
- **HIST-D.** Песня — это своя партия на каждой дорожке плюс общая для всех дорожек аранжировка.
- **shared.** Песню слышно на каждой дорожке.
- **distractor.** Песню играет только гитара, а барабаны и бас импровизируют наугад. Такие дорожки только мешают.

**В коде это:** D каналов; `scenario = "shared"` или `"distractor"`.

**Что на картинке.** Две открытые кассеты-«пульта» рядом.
- Слева лиса, медведь и кролик играют по одним нотам.
- Справа по нотам играет только лиса. Медведь и кролик играют с закрытыми глазами, ноты разлетаются хаотично.

**Prompt.**
> Split scene of two opened multitrack cassettes shown as small stages. Left stage: a fox with a guitar, a bear with
> drums and a rabbit with a bass all read from the same sheet of music, notes flowing in neat matching lines. Right
> stage: only the fox reads the sheet music; the bear and the rabbit play with eyes closed, their notes flying out in
> random chaotic swirls.

**Подпись.** shared — песню слышно на всех дорожках; distractor — только на одной.

---

## 04. Что выдаёт метод: стопка, корзина, полка (раздел 2.2)

**Аналогия.** Каждая кассета заканчивает в одном из трёх мест:
- **стопка своей песни** (класс k);
- **корзина «не песня»** (−1, «это фон»);
- **полка «не знаю»** (−2) — для песен, про которые непонятно, какая это песня.

Полка и корзина — разные вещи. Выкинуть хорошую запись в корзину — ошибка, а честно сказать «не знаю» — нет.

**В коде это:** метки k ≥ 0, −1, −2. Корзина это или полка, решает источник отказа (S1, S3, C1, CX, N1, N2).

**Что на картинке.** Фьюз стоит посередине.
- Слева стеллаж с цветными стопками кассет.
- Справа корзина с серыми кассетами.
- Отдельно маленькая полка, где сидят цветные кассеты с вопросительными знаками над головой.

**Prompt.**
> A calm capybara sound engineer in big blue headphones stands in the middle of the studio. To the left, a tall
> shelf with neat color-coded piles of cassette-tape characters; to the right, a round bin full of grumpy grey
> crumpled cassettes; off to the side, a small separate shelf where a few colorful cassettes sit looking puzzled with
> question-mark symbols floating above them.

**Подпись.** Три исхода: класс, «это фон» (−1) и «не знаю» (−2).

---

## 05. Spearman: ёжик сверяет нотные ленты (раздел 2.3)

**Аналогия.**
- Ёжик Спир кладёт две нотные ленты рядом и сверяет: когда у одной мелодия идёт вверх, идёт ли вверх и у другой?
- Громкость его не волнует. Он сравнивает только порядок нот — какая выше, какая ниже, — поэтому тихая и громкая
  записи одной песни для него одинаковы.
- Сверяет он доля в долю. Если один музыкант вступил позже, ленты разъезжаются, и ёжик хмурится.

**В коде это:** корреляция рангов ρ, расстояние (1 − ρ) / 2, без выравнивания (`spearman_map`).

**Что на картинке.** Ёжик за столом с двумя длинными нотными лентами. На одной ноты крошечные (тихая запись), на
другой огромные (громкая), но мелодия одна, и линии соединяют ноты одна к одной; ёжик доволен. На маленькой
вставке те же ленты сдвинуты на пару долей, линии перекошены, ёжик озадачен.

**Prompt.**
> A small hedgehog at a desk compares two long strips of sheet music laid side by side. One strip has tiny notes,
> the other has huge notes, but both follow the same up-and-down contour, and thin connecting lines link note to
> note; the hedgehog smiles. A small inset panel shows the same two strips misaligned by a couple of beats, the
> connecting lines crooked, and the hedgehog scratching its head.

**Подпись.** Spearman: совпадает ли мелодия доля в долю, независимо от громкости.

---

## 06. Scattering: енот и эквалайзер (раздел 2.3)

**Аналогия.**
- Енот Скат включает эквалайзер на всю кассету. Эквалайзер показывает, какие ритмы и частоты звучат и насколько
  громко, усреднив по всей записи.
- По такому отпечатку сразу видно, вальс это или барабанное соло. Бренчание даёт отпечаток другого вида.
- Но куда именно падают украшения, эквалайзер не видит. Четыре аранжировки одной мелодии дают одинаковые
  столбики.
- Поэтому енот помогает разложить кассеты по мелодиям, а аранжировки потом делит кот.

**В коде это:** вейвлет-фильтры, модуль и усреднение по времени (`scattering_features`). В DistFuse вес у енота
двойной.

**Что на картинке.** Енот в наушниках у эквалайзера с цветными столбиками. Перед ним четыре кассеты одного цвета
(одна мелодия, разные аранжировки), и над каждой одинаковый рисунок столбиков; енот пожимает плечами. Серая
кассета бренчания даёт совсем другой, неровный рисунок.

**Prompt.**
> A raccoon wearing headphones sits at a small equalizer with colorful vertical bars. In front of it stand four
> cassette-tape characters of the same color, and above each one floats an identical bar pattern; the raccoon
> shrugs, unable to tell them apart. Beside them a grumpy grey crumpled cassette produces a very different, messy,
> jagged bar pattern.

**Подпись.** Scattering отличает мелодии и бренчание, но не аранжировки.

---

## 07. Ordinal patterns: воробей и стрелочки (раздел 2.3)

**Аналогия.**
- Воробей Орди слушает по три ноты подряд и записывает только их порядок стрелочками: «вверх-вверх»,
  «вверх-вниз», «вниз-вверх» и так далее. Всего шесть рисунков.
- Потом он считает, какие рисунки встречаются чаще: сначала у соседних нот, потом у нот через 4 доли, потом
  через 16.
- Громкость ему безразлична, одиночный треск почти не сбивает счёт. У бренчания свой «почерк» стрелочек.
- Это шаг +O: новый взгляд в stage 1 с весом 1.

**В коде это:** паттерны Bandt–Pompe порядка 3 на лагах 1, 4 и 16, корень частот, косинусное расстояние
(`ordinal_profile`).

**Что на картинке.** Воробей сидит на нотном стане, три ноты подсвечены. В блокноте шесть маленьких
значков-«зигзагов» и столбики подсчёта под ними. Рядом три маленьких панели с разным темпом: ноты подряд, реже,
совсем редко.

**Prompt.**
> A sparrow perched on a musical staff with three consecutive notes highlighted. It holds a notepad showing six
> small zigzag arrow icons (up-up, up-down, down-up, and so on) with little tally bars under each. Three small side
> panels show the same staff read at different tempos: every note, every fourth note, every sixteenth note.

**Подпись.** Ordinal: как часто мелодия идёт вверх, вниз или разворачивается — на трёх темпах.

---

## 08. ECDF: три совы с разными шкалами (раздел 2.3)

**Аналогия.**
- Три совы-судьи оценивают, насколько похожи пары кассет. Шкалы у них разные: одна ставит от 0 до 1, другая
  от 0 до 100, третья скромничает и ставит доли процента. Сложить такие баллы нельзя.
- Поэтому каждая оценка превращается в место в рейтинге своей судьи: «эта пара похожее, чем 90% всех пар».
- Места уже сравнимы. Их складывают с весами ёжик : енот : воробей = 1 : 2 : 1 и усредняют по дорожкам.

**В коде это:** `ecdf_map`, затем взвешенная сумма и среднее по каналам.

**Что на картинке.** Три совы с очень разными табличками: крошечной, огромной и стрелочным циферблатом. От каждой
стрелка ведёт к общему пьедесталу со ступенями мест, без цифр. Дальше весы, на чашах которых складываются
результаты.

**Prompt.**
> Three owl judges hold very different score signs: one a tiny card, one a giant board, one a round dial gauge.
> From each owl an arrow leads to a shared three-step winners' podium, turning their scores into places; beyond the
> podium a balance scale gently combines the results, with one side holding a slightly bigger weight.

**Подпись.** ECDF: баллы разных судей превращаются в места, и места уже можно складывать.

---

## 09. HDBSCAN: толпы кассет на полу (раздел 2.3)

**Аналогия.**
- Фьюз раскладывает кассеты на большом полу так, чтобы похожие лежали рядом.
- Где кассеты сбились в плотную толпу, получается стопка одной мелодии. Чтобы считаться стопкой, толпе нужно
  хотя бы 30 кассет.
- Кассета, вокруг которой пусто, — одиночка. Её отправляют в корзину «не песня».
- Это первое решение «бренчание или песня».

**В коде это:** HDBSCAN, `min_cluster_size = 30`, `min_samples = 10`; шум → −1 (источник S1).

**Что на картинке.** Пол студии сверху. Кассеты-человечки собрались в три плотные цветные толпы, по полу
разбросаны одинокие серые кассеты. Фьюз мягко сметает одиночку метлой в сторону корзины.

**Prompt.**
> Top-down view of a cozy studio floor. Cassette-tape characters gather in three dense, colorful crowds (blue,
> orange, green), while a few lonely grey cassettes stand scattered in the empty space between them. A calm capybara
> sound engineer in big blue headphones gently sweeps one lonely grey cassette with a soft broom toward a round bin
> at the edge.

**Подпись.** HDBSCAN: плотные толпы — группы, одиночки — шум (−1).

---

## 10. Stage 2: кот делит стопку на аранжировки (раздел 2.4)

**Аналогия.** Кот-продюсер берёт одну стопку — одна мелодия, аранжировки вперемешку — и делит её на аранжировки.
- Слушает через фильтр, который глушит треск.
- Пробует делить по-разному и оставляет то деление, которое держится при разных настройках.
- Для контроля перемешивает кассеты наугад. Если и в перемешанной куче «находятся» подстопки, деление ничего не
  стоит, и стопка остаётся целой.
- Кассеты, в которых кот сомневается, решает голосование ближайших уверенных кассет. Если за лучший вариант
  меньше 80% голосов, кассета едет на полку «не знаю».

**В коде это:** медианный фильтр, Spearman в группе, `engine_auto` (плато устойчивости, permutation-null),
дораздача с `conf = 0.8`, −2 (источник S3).

**Что на картинке.**
- Кот с лупой делит одну стопку на четыре маленьких разного цвета.
- Сбоку контрольный лоток с перемешанными кассетами, где стопок нет; кот сверяется с ним.
- Пара кассет сидит на маленькой полке «не знаю».

**Prompt.**
> A meticulous grey cat producer with a magnifying glass sits at a worktable, splitting one pile of same-colored
> cassette-tape characters into four smaller piles, each gaining a slightly different color tint. To the side, a
> control tray holds shuffled cassettes that form no piles at all, and the cat glances at it to double-check. A
> couple of cassettes wait on a small separate shelf with question-mark symbols above them.

**Подпись.** Stage 2: деление группы на классы с проверкой на перемешанных данных; сомнительное — на полку
«не знаю».

---

## 11. Сдвиг в stage 2 (DistLagFuse): линейка ±10 (раздел 2.4)

**Аналогия.**
- Кот заметил, что две записи одной аранжировки часто не совпадают по простой причине: один музыкант вступил на
  несколько долей позже.
- Теперь перед сравнением кот сдвигает одну ленту относительно другой, не дальше чем на 10 долей в каждую
  сторону, и берёт лучшее совпадение.
- Соседняя аранжировка сдвинута дальше, чем дотягивается линейка (у mono_up — на 20 долей), поэтому аранжировки
  не сливаются.

**В коде это:** максимум Spearman по циклическим сдвигам |s| ≤ L, где L = 10 при T = 500 и round(10·T/500) при
другой длине (`group_lag_spearman`).

**Что на картинке.**
- Кот на световом столе сдвигает одну полоску ленты поверх другой. Рядом короткая линейка с подсвеченным окном
  вокруг центра.
- Полоска той же аранжировки встаёт на место внутри окна, вокруг искорки.
- Третья полоска, соседней аранжировки, совпала бы только за концом линейки, и кот качает головой.

**Prompt.**
> A grey cat producer at a glowing light table slides one translucent strip of music tape over another, guided by a
> short ruler with a highlighted window around its center. The matching strip snaps into alignment inside the window
> with little sparkles. A third strip lies nearby whose matching point is clearly beyond the end of the ruler, and the
> cat shakes its head.

**Подпись.** Сдвиг в stage 2: допуск ±10 прощает опоздание, но не сливает аранжировки.

---

## 12. Сдвиг в stage 1 и предпроверка (разделы 2.3 и 3.1)

**Аналогия.**
- Ту же линейку можно дать Фьюзу на грубой сортировке. Риск в том, что со сдвигом любые две кассеты кажутся
  чуть похожее, и бренчание может «прилипнуть» к какой-то мелодии.
- Поэтому до прогона проверили: бренчание становится ближе ко всем мелодиям одинаково (разница +0.003 при
  допуске 0.02), а свои пары сближаются заметно сильнее.
- Линейку разрешили. Аранжировки при этом тоже сближаются, так что делить их всё равно коту.

**В коде это:** `lag_spearman_map` в stage 1 (шаг «+сдвиг1»), предпроверка `lag1_precheck`.

**Что на картинке.** Фьюз держит ту же короткую линейку над полом с толпами кассет. Серая кассета бренчания стоит
ровно посередине между толпами. Магниты над толпами тянут к ней одинаково слабые линии, и весы рядом уравновешены.

**Prompt.**
> A calm capybara sound engineer in big blue headphones holds a short ruler with a highlighted center window above
> a studio floor with several colorful crowds of cassette-tape characters. A grumpy grey crumpled cassette stands
> exactly in the middle between the crowds; small magnets above each crowd pull on it with equally faint lines, and
> a little balance scale nearby rests perfectly level.

**Подпись.** Сдвиг в stage 1 разрешён, потому что бренчание не тянется ни к одной мелодии сильнее других.

---

## 13. DF и DLF: общий пульт или эксперты по дорожкам (раздел 2.5)

**Аналогия.** Многодорожечные записи можно сортировать двумя способами.
- **Фьюз (DF)** слушает все дорожки сразу и ставит одну общую оценку похожести — среднее по дорожкам.
- **DistLabelFuse (DLF):** каждый эксперт сортирует только свою дорожку — лиса гитару, медведь барабаны, кролик
  бас. У каждого всего 20 вариантов партии, даже когда песен 500.
- Решения экспертов потом собираются вместе (сцена 14).

**В коде это:** усреднение матриц каналов (DF) против полного DistFuse в каждом канале (DLF).

**Что на картинке.** Картинка делится пополам.
- Слева Фьюз за микшерным пультом сводит три фейдера в одну стрелку.
- Справа лиса, медведь и кролик сидят каждый за своим маленьким столом со своими стопками.

**Prompt.**
> Split composition. Left half: a calm capybara sound engineer in big blue headphones at a mixing console,
> blending three track faders into a single combined output. Right half: a fox with a guitar, a bear with drumsticks
> and a rabbit with a bass guitar, each sitting at their own small sorting desk with their own small piles of
> cassette-tape characters.

**Подпись.** DF усредняет каналы, DLF сортирует каждый канал отдельно.

---

## 14. DistLabelFuse: бирки и достройка (раздел 2.5)

**Аналогия.**
- Каждая кассета получает бирку из трёх меток, например: гитара 3, барабаны 7, бас 1.
- Если такую бирку носят хотя бы 5 кассет, это настоящая песня.
- Редкая бирка значит, что какой-то эксперт ошибся или промолчал. Кассете подбирают ближайшую настоящую бирку:
  ту, где совпадает больше всего меток.
- Если все три эксперта назвали кассету бренчанием, она едет в корзину. Если подходящей бирки не нашлось — на
  полку «не знаю».

**В коде это:** поддержанные кортежи (`MIN_SUPPORT = 5`), `repair_cost`, источники C1 (−1) и CX (−2).

**Что на картинке.**
- У кассет бирки из трёх цветных точек.
- На доске приколоты частые сочетания точек, и под каждым толпятся кассеты.
- Одинокая кассета с «чужой» точкой: лиса перевешивает ей бирку на ближайшее сочетание с доски.

**Prompt.**
> Cassette-tape characters wear little tags with three colored dots each. On a cork board, the common three-dot
> combinations are pinned, and groups of cassettes gather under each one. A lone cassette has a tag where one dot is
> the wrong color; a fox gently re-pins its tag to match the closest combination on the board, while a bear and a
> rabbit nod.

**Подпись.** DistLabelFuse: частые кортежи меток — классы, редкие достраиваются до ближайшего.

---

## 15. Правило фона L / R / LR: совет экспертов (раздел 2.6)

**Аналогия.** Над решениями Фьюза заседает совет экспертов по дорожкам.
- **L.** Каждый эксперт по своей дорожке говорит «бренчание», а Фьюз положил кассету в стопку или на полку. Тогда
  кассета переезжает в корзину.
- **R.** Фьюз выкинул кассету в корзину, но эксперты единогласно этого не подтверждают. Тогда кассета переезжает
  на полку «не знаю». Стопки при этом не меняются — меняется только то, что названо бренчанием.
- **LR** — оба правила сразу.

**В коде это:** `background_rule`; «единогласие каналов» — объект оказался шумом stage 1 в каждом канале; источники
N1 (−1) и N2 (−2).

**Что на картинке.**
- Фьюз за столом. Лиса, медведь и кролик хором поднимают серые таблички с каракулями, и одна кассета едет из
  стопки в корзину (L).
- В другом углу таблички подняты вразнобой, и кассета едет из корзины на полку «не знаю» (R).

**Prompt.**
> A calm capybara sound engineer in big blue headphones sits at a desk while a council of a fox, a bear and a rabbit
> raise grey signs with scribble icons. In one corner, all three raise their signs together and a colorful cassette
> slides from a pile into the bin. In the other corner, the signs are raised unevenly, and a grey cassette climbs out
> of the bin onto a small shelf with a question-mark symbol.

**Подпись.** Правило фона: единогласие каналов отправляет в фон (L) или снимает сомнительный фон (R).

---

## 16. Метрики: пингвин-ревизор (раздел 2.7)

**Аналогия.**
- В конце приходит пингвин-ревизор с запечатанным конвертом правильных ответов. До этого конверт никто не видел.
- Пингвин проверяет стопки: в каждой ли одна песня и не разбросана ли одна песня по нескольким стопкам. Это ARI.
- Каждую кассету из корзины и с полки он ставит на отдельный маленький пьедестал. Каждая бренчалка и в его
  ответах стоит отдельно. Пары с такими кассетами не считаются ни в плюс, ни в минус, поэтому нельзя выиграть,
  свалив всё бренчание в одну кучу.
- Отдельно пингвин проверяет корзину: там ли только бренчание и всё ли бренчание туда попало. Это F1 фона.

**В коде это:** ARI singleton, `bg_f1_B`, `bg_leak_rate`. Истинные метки используются только в метриках.

**Что на картинке.**
- Пингвин с планшетом и раскрытым конвертом осматривает стопки.
- Отдельные кассеты стоят каждая на своём крошечном пьедестале.
- Над корзиной висит лупа.

**Prompt.**
> A penguin auditor with a clipboard and an opened envelope inspects neat color-coded piles of cassette-tape
> characters. Nearby, several individual cassettes each stand on their own tiny separate pedestal. A large
> magnifying glass hovers over a bin of grumpy grey cassettes as the penguin checks it carefully.

**Подпись.** Метрики: ARI по всем объектам (неназначенные — по одному) и F1 фона.
