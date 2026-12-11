"""«Как пользоваться» для FreeMoCap Enhanced: окно с инструкцией (русский и английский).

Открывается кнопкой в окне приветствия FreeMoCap и в панели «Актёры».
"""
HELP = {
    "ru": {
        "title": "Как пользоваться",
        "close": "Понятно",
        "html": """
<h2>FreeMoCap Enhanced — как пользоваться</h2>
<p>Мод снимает <b>2–4 актёров сразу</b> обычными камерами и делает из дубля готовый материал для кат-сцены:
отдельный скелет на каждого актёра, выгрузку в Blender и Unity, предметы, удары, план камеры и лицо.</p>

<h3>1. Подготовка (один раз на расстановку)</h3>
<ul>
<li><b>Камеры:</b> минимум 2, лучше 3–4, вокруг площадки, на высоте груди–головы, чтобы каждого актёра видели
хотя бы две камеры. Кнопка «Проверить расстановку камер» в панели «Актёры» покажет на плане пола, где актёра
видно хорошо, а где будет «слепое пятно».</li>
<li><b>Калибровка:</b> обычная калибровка FreeMoCap доской с узором (вкладка камер → калибровка). Программа
запоминает, где стоит каждая камера. После любого сдвига камеры — калибровать заново.</li>
<li><b>Свет:</b> ровный, без тёмных углов. Если камера даёт почти чёрный кадр, мод сам включит ей
автоматическую выдержку.</li>
</ul>

<h3>2. Съёмка</h3>
<ol>
<li>«Новая сессия» → выберите, сколько актёров в кадре.</li>
<li>На камерах сразу виден <b>живой скелет</b>. Если кого-то не видно, появится надпись «людей 1 из 3 —
кого-то не видно».</li>
<li>По желанию:
  <ul>
  <li>метки на груди (ArUco 40–43) — чтобы «Актёр 1» всегда был тем же человеком;</li>
  <li>метки на оружии и предметах — кнопка «Метки для предметов»;</li>
  <li>звук — кнопка «Записать звук», в начале дубля хлопнуть в ладоши;</li>
  <li>лицо — отдельная программа «Захват лица» на том же компьютере. Включить её запись <b>до</b> записи
  FreeMoCap и выключить <b>после</b>.</li>
  </ul></li>
<li>Запишите дубль как обычно в FreeMoCap.</li>
</ol>

<h3>3. Обработка — сама</h3>
<p>После записи FreeMoCap обработает видео, и дубль сам уйдёт во вкладку <b>«Актёры»</b>; обработка там
начнётся сама. Можно и вручную: выбрать папку записи → «Обработать».</p>
<p>Что мод делает сам:</p>
<ul>
<li>находит людей на каждом кадре каждой камеры (133 точки на человека, вместе с пальцами и лицом);</li>
<li>понимает, что человек на разных камерах — один и тот же актёр, и строит его в 3D;</li>
<li>следит, чтобы актёры не путались, даже когда проходят друг за другом, входят и выходят;</li>
<li>выравнивает камеры по времени (по вспышке или по времени кадров);</li>
<li>чистит движение: кости одной длины, стопы стоят на полу и не скользят, пальцы не дёргаются, касания
между актёрами сохраняются;</li>
<li>ищет предметы и удары: кто, кого, чем и куда;</li>
<li>сажает лицо из программы «Захват лица» на нужного актёра по времени; если лица нет, а звук есть,
двигает губы по голосу;</li>
<li>составляет план камеры для кат-сцены: общий, двое, через плечо, крупно на говорящего, наезд на удар.</li>
</ul>
<p>В конце панель показывает по каждому актёру: сколько времени он был виден, насколько точно сходятся камеры
и где были пропуски или скачки.</p>

<h3>4. Проверка и правка</h3>
<p>Кнопка <b>«Просмотр и правка»</b>: 3D рядом с видео камер. Здесь можно:</p>
<ul>
<li>поменять местами актёров, если они всё же перепутались;</li>
<li>обрезать начало и конец;</li>
<li>нарезать куски для игры (стойка, ходьба, удар);</li>
<li>примерить движение на своего героя;</li>
<li>посмотреть полосу лица.</li>
</ul>
<p>Правки сохраняются и применяются без повторного поиска людей.</p>

<h3>5. Выгрузка</h3>
<ul>
<li><b>«Собрать в Blender»</b> — все актёры в одном файле <code>all_actors.blend</code>.</li>
<li><b>«Выгрузить для Unity»</b> — анимация Humanoid на каждого актёра, предметы, удары, план камеры,
лицо.</li>
<li><b>В Unity:</b> папку <code>unity/MocapTools</code> один раз положить в Assets. Выгрузку дубля тоже
положить в Assets. Затем <b>Tools → Мокап → Собрать кат-сцену</b>: выбрать героя на каждого актёра, нажать
кнопку. Получится Timeline с героями, оружием в руках, звуком, ударами, камерой и мимикой.</li>
</ul>

<h3>Если что-то не так</h3>
<ul>
<li><b>Актёр пропадает</b> — его видит меньше двух камер. Переставьте камеры (поможет «Проверить
расстановку камер»).</li>
<li><b>Актёры перепутались</b> — исправьте в «Просмотр и правка» или наденьте метки на грудь.</li>
<li><b>Камера висит на «Connecting…»</b> — камера не отдаёт картинку. Телефон через Camo: сначала откройте Camo на
телефоне и Camo Studio на компьютере.</li>
<li>Подробности ошибок — в «Журнале» внизу панели «Актёры».</li>
</ul>
""",
    },
    "en": {
        "title": "How to use",
        "close": "Got it",
        "html": """
<h2>FreeMoCap Enhanced — how to use</h2>
<p>The add-on records <b>2–4 actors at once</b> with ordinary cameras and turns the take into cutscene material:
one skeleton per actor, Blender and Unity export, props, hits, a camera plan and the face.</p>

<h3>1. Setup (once per camera layout)</h3>
<ul>
<li><b>Cameras:</b> at least 2, better 3–4, around the stage, at chest to head height, so every actor is seen by
at least two cameras. “Check camera placement” in the Actors panel shows on a floor plan where actors are seen
well and where the blind spots are.</li>
<li><b>Calibration:</b> the normal FreeMoCap calibration with the pattern board (cameras tab → calibration). It
records where each camera stands. Re-calibrate after moving any camera.</li>
<li><b>Light:</b> even, no dark corners. If a camera gives an almost black picture, the add-on switches it to
auto exposure by itself.</li>
</ul>

<h3>2. Recording</h3>
<ol>
<li>“New session” → choose how many actors are in the frame.</li>
<li>A <b>live skeleton</b> is drawn over the cameras. If someone is not seen, a red warning shows how many
people are seen out of how many (the warning text is in Russian for now).</li>
<li>Optional:
  <ul>
  <li>chest badges (ArUco 40–43), so “Actor 1” is always the same person;</li>
  <li>markers on weapons and props — “Prop markers” button;</li>
  <li>sound — “Record audio”, clap once at the start of the take;</li>
  <li>face — the separate Face Capture app on the same computer. Start its recording <b>before</b> FreeMoCap and
  stop it <b>after</b>.</li>
  </ul></li>
<li>Record the take as usual in FreeMoCap.</li>
</ol>

<h3>3. Processing — automatic</h3>
<p>When FreeMoCap finishes processing, the take goes to the <b>Actors</b> tab and processing starts there by
itself. You can also do it by hand: pick the recording folder → “Process”.</p>
<p>What the add-on does by itself:</p>
<ul>
<li>finds people on every frame of every camera (133 points per person, fingers and face included);</li>
<li>works out that a person on different cameras is the same actor and builds them in 3D;</li>
<li>keeps actors apart, even when they cross, walk in or walk out;</li>
<li>lines the cameras up in time (by a flash or by frame times);</li>
<li>cleans the motion: constant bone lengths, feet planted without sliding, steady fingers, contacts between
actors kept;</li>
<li>finds props and hits: who, whom, with what, where;</li>
<li>attaches the face from Face Capture to the right actor by time; with no face but with sound, moves the lips
from the voice;</li>
<li>plans the cutscene camera: wide, two-shot, over-the-shoulder, close-up on the speaker, push-in on a hit.</li>
</ul>
<p>At the end the panel shows for each actor: how long they were seen, how well the cameras agree, and where
there were gaps or jumps.</p>

<h3>4. Review and fix</h3>
<p><b>“Preview and fix”</b>: 3D next to the camera videos. Here you can:</p>
<ul>
<li>swap actors if they still got mixed up;</li>
<li>trim the start and end;</li>
<li>cut clips for the game (idle, walk, attack);</li>
<li>preview the motion on your own hero;</li>
<li>see the face strip.</li>
</ul>
<p>Edits are saved and re-applied without searching for people again.</p>

<h3>5. Export</h3>
<ul>
<li><b>“Build in Blender”</b> — all actors in one <code>all_actors.blend</code>.</li>
<li><b>“Export for Unity”</b> — a Humanoid animation per actor, props, hits, camera plan, face.</li>
<li><b>In Unity:</b> put the <code>unity/MocapTools</code> folder into Assets once. Put the take export into
Assets too. Then <b>Tools → Мокап → Собрать кат-сцену</b> (Build cutscene): pick a hero for each actor and press
the button. You get a Timeline with heroes, weapons in hand, sound, hits, camera and facial animation.</li>
</ul>

<h3>If something is wrong</h3>
<ul>
<li><b>An actor disappears</b> — fewer than two cameras see them. Move the cameras (“Check camera placement”
helps).</li>
<li><b>Actors got mixed up</b> — fix it in “Preview and fix”, or use chest badges.</li>
<li><b>A camera hangs on “Connecting…”</b> — it gives no picture. Phone through Camo: open Camo on the phone and
Camo Studio on the PC first.</li>
<li>Error details are in the “Log” at the bottom of the Actors panel.</li>
</ul>
""",
    },
}


_PREFS = None


def _prefs_path():
    import os
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "enhanced_prefs.json")


def get_lang():
    """язык мода: сохранённый выбор, иначе язык Windows (ru для ru/kk/uk/be, иначе en)"""
    import json
    try:
        with open(_prefs_path(), encoding="utf-8") as fh:
            lang = json.load(fh).get("lang")
            if lang in ("ru", "en"):
                return lang
    except Exception:
        pass
    try:
        from PySide6.QtCore import QLocale
        return "ru" if QLocale.system().name().lower()[:2] in ("ru", "kk", "uk", "be") else "en"
    except Exception:
        return "en"


def set_lang(lang):
    """запомнить выбор языка (окно приветствия, выбор режима, инструкция)"""
    import json
    if lang not in ("ru", "en"):
        return
    try:
        p = _prefs_path()
        try:
            with open(p, encoding="utf-8") as fh:
                d = json.load(fh)
        except Exception:
            d = {}
        d["lang"] = lang
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(d, fh, ensure_ascii=False, indent=1)
    except Exception:
        pass


def show_help(parent=None, lang=None, on_lang=None):
    """Окно инструкции. Кнопки RU / EN переключают язык прямо в нём; on_lang(lang) — сообщить окну, откуда открыли."""
    from PySide6.QtWidgets import QDialog, QHBoxLayout, QPushButton, QTextBrowser, QVBoxLayout
    cur = {"lang": lang if lang in HELP else get_lang()}
    dlg = QDialog(parent)
    dlg.resize(780, 720)
    lay = QVBoxLayout(dlg)
    top = QHBoxLayout()
    top.addStretch()
    btns = {}
    for code in ("ru", "en"):
        b = QPushButton(code.upper())
        b.setFixedWidth(50)
        btns[code] = b
        top.addWidget(b)
    lay.addLayout(top)
    text = QTextBrowser()
    text.setStyleSheet("QTextBrowser { font-size: 13px; padding: 8px; }")
    lay.addWidget(text, 1)
    row = QHBoxLayout()
    row.addStretch()
    ok = QPushButton()
    ok.clicked.connect(dlg.accept)
    row.addWidget(ok)
    lay.addLayout(row)

    def refresh():
        h = HELP[cur["lang"]]
        dlg.setWindowTitle(h["title"])
        text.setHtml(h["html"])
        ok.setText(h["close"])
        for code, b in btns.items():
            on = code == cur["lang"]
            b.setStyleSheet("font-size: 13px; font-weight: bold; padding: 4px 8px; border-radius: 4px; "
                            + ("color: white; background-color: #1565c0; border: 1px solid #1565c0;" if on else
                               "background-color: #e3f2fd; border: 1px solid #1565c0;"))

    def switch(code):
        cur["lang"] = code
        set_lang(code)
        refresh()
        if on_lang:
            try:
                on_lang(code)
            except Exception:
                pass

    for code, b in btns.items():
        b.clicked.connect(lambda _=False, c=code: switch(c))
    refresh()
    dlg.exec()
