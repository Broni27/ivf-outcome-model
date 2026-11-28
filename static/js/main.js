const I18N = {
    en: {
        brand: "IVF desk",
        tabPredict: "Single case",
        tabBatch: "Batch CSV",
        settings: "Settings",
        activeModel: "Active model",
        metricAuc: "ROC-AUC",
        metricF1: "F1",
        metricAccuracy: "Accuracy",
        metricRecall: "Recall",
        formTitle: "New case",
        formLead: "Two ages are required. Leave a field empty when the value was not measured.",
        wifeAge: "Woman's age",
        husbandAge: "Partner's age",
        amh: "AMH, ng/mL",
        bmi: "BMI",
        endo: "Endometrium, mm",
        follicles: "Follicles",
        excellent: "Excellent blastocysts",
        poor: "Poor blastocysts",
        predict: "Estimate",
        clear: "Clear",
        emptyTitle: "No estimate yet",
        emptyLead: "The result stays on this page, so you can change one value and run it again.",
        successChance: "chance of pregnancy",
        successProb: "Pregnancy",
        failureProb: "No pregnancy",
        callPregnancy: "Leans toward pregnancy",
        callNone: "Leans toward no pregnancy",
        dossierTitle: "Data behind this model",
        drivers: "Strongest signals",
        disclaimer: "This is a statistical estimate from historical cycles, not a clinical decision.",
        source: "Source file",
        records: "Cycles in file",
        balance: "Outcomes in file",
        features: "Features",
        split: "Split",
        protocol: "How it was scored",
        trainRows: "Training rows",
        testRows: "Test rows",
        algorithm: "Algorithm",
        noDrivers: "This model does not expose feature strengths.",
        settingsTitle: "Model",
        settingsLead: "The active model is used for every new estimate and for batch scoring. Figures below come from that model.",
        switched: "Model updated",
        chooseFile: "Choose a CSV or drop it here",
        batchTitle: "Score a CSV",
        batchLead: "Semicolon-separated file, comma decimals. Up to 1000 rows. Ages are required.",
        runBatch: "Run batch",
        template: "Download template",
        rows: "Rows",
        predictedSuccess: "Predicted pregnancy",
        predictedFailure: "Predicted none",
        batchErrors: "Could not score",
        filterAll: "All",
        filterSuccess: "Pregnancy",
        filterFailure: "No pregnancy",
        colRow: "Row",
        colCall: "Call",
        historyTitle: "Recent cases",
        clearHistory: "Clear history",
        agesRequired: "Enter both ages.",
        ageRange: "Check that the ages are inside the allowed range.",
        predictFailed: "The model could not score this case.",
        batchNeedFile: "Choose a CSV file first.",
        batchFailed: "The file could not be scored.",
        no_file: "Choose a CSV file first.",
        bad_type: "Only CSV files are accepted.",
        unreadable: "The file could not be read. Check the encoding.",
        invalid_csv: "The file needs the woman's age and the partner's age columns.",
        empty: "The file has no rows.",
        too_many: "The file has more than 1000 rows.",
        predict_error: "The model could not score this file.",
        outcomeNo: "no pregnancy",
        outcomeYes: "pregnancy",
        working: "Working…",
        close: "Close"
    },
    ru: {
        brand: "Стол ЭКО",
        tabPredict: "Один случай",
        tabBatch: "Пакет CSV",
        settings: "Настройки",
        activeModel: "Активная модель",
        metricAuc: "ROC-AUC",
        metricF1: "F1",
        metricAccuracy: "Точность",
        metricRecall: "Полнота",
        formTitle: "Новый случай",
        formLead: "Обязательны два возраста. Пустое поле значит, что показатель не измеряли.",
        wifeAge: "Возраст женщины",
        husbandAge: "Возраст партнёра",
        amh: "АМГ, нг/мл",
        bmi: "ИМТ",
        endo: "Эндометрий, мм",
        follicles: "Фолликулы",
        excellent: "Бластоцисты отличного качества",
        poor: "Бластоцисты низкого качества",
        predict: "Оценить",
        clear: "Очистить",
        emptyTitle: "Оценки ещё нет",
        emptyLead: "Результат остаётся на этой странице: можно поменять одно значение и посчитать снова.",
        successChance: "вероятность беременности",
        successProb: "Беременность",
        failureProb: "Нет беременности",
        callPregnancy: "Склоняется к беременности",
        callNone: "Склоняется к отсутствию беременности",
        dossierTitle: "Данные этой модели",
        drivers: "Сильные признаки",
        disclaimer: "Это статистическая оценка по прошлым циклам, а не клиническое решение.",
        source: "Файл",
        records: "Циклов в файле",
        balance: "Исходы в файле",
        features: "Признаки",
        split: "Разбиение",
        protocol: "Как считали качество",
        trainRows: "Строк обучения",
        testRows: "Строк теста",
        algorithm: "Алгоритм",
        noDrivers: "Эта модель не сообщает силу признаков.",
        settingsTitle: "Модель",
        settingsLead: "Активная модель считает каждый новый случай и весь пакет. Цифры ниже относятся к ней.",
        switched: "Модель переключена",
        chooseFile: "Выберите CSV или перетащите его сюда",
        batchTitle: "Оценить CSV",
        batchLead: "Файл с разделителем «;» и десятичной запятой. Не больше 1000 строк. Возрасты обязательны.",
        runBatch: "Запустить пакет",
        template: "Скачать шаблон",
        rows: "Строк",
        predictedSuccess: "Прогноз: беременность",
        predictedFailure: "Прогноз: нет",
        batchErrors: "Не удалось оценить",
        filterAll: "Все",
        filterSuccess: "Беременность",
        filterFailure: "Нет беременности",
        colRow: "Строка",
        colCall: "Вывод",
        historyTitle: "Недавние случаи",
        clearHistory: "Очистить историю",
        agesRequired: "Введите оба возраста.",
        ageRange: "Проверьте, что возрасты в допустимых границах.",
        predictFailed: "Модель не смогла оценить этот случай.",
        batchNeedFile: "Сначала выберите CSV.",
        batchFailed: "Файл не удалось оценить.",
        no_file: "Сначала выберите CSV.",
        bad_type: "Нужен файл CSV.",
        unreadable: "Файл не прочитался. Проверьте кодировку.",
        invalid_csv: "В файле нужны столбцы возраста женщины и партнёра.",
        empty: "В файле нет строк.",
        too_many: "В файле больше 1000 строк.",
        predict_error: "Модель не смогла оценить файл.",
        outcomeNo: "нет беременности",
        outcomeYes: "беременность",
        working: "Считаю…",
        close: "Закрыть"
    }
};

const COPY = {
    models: {
        v3: {
            en: ["Holdout model", "Same updated file. Quality measured on patients the model did not train on."],
            ru: ["Контрольная модель", "Тот же обновлённый файл. Качество измерено на пациентах, которых модель не видела при обучении."]
        },
        updated: {
            en: ["Updated model", "Same file as v3, but scaling and SMOTE were fit before the split, so the headline score is inflated."],
            ru: ["Обновлённая модель", "Тот же файл, что у v3, но масштабирование и SMOTE посчитаны до разбиения, поэтому заявленная оценка завышена."]
        },
        improved: {
            en: ["Improved model", "Earlier model on combined_data.csv with 16 features."],
            ru: ["Улучшенная модель", "Более ранняя модель на combined_data.csv, 16 признаков."]
        },
        original: {
            en: ["Original SVM", "First support-vector model on combined_data.csv."],
            ru: ["Исходная SVM", "Первая модель на методе опорных векторов и файле combined_data.csv."]
        }
    },
    splits: {
        holdout_80_20: { en: "80% train / 20% locked test", ru: "80% обучение / 20% закрытый тест" },
        random_75_25: { en: "75% / 25% after resampling", ru: "75% / 25% после размножения классов" },
        legacy: { en: "Earlier training split", ru: "Прежняя схема разбиения" }
    },
    protocols: {
        train_only: { en: "Preprocessing fit on training rows only", ru: "Предобработка только на обучающих строках" },
        before_split: { en: "Preprocessing fit on the full file, including test rows", ru: "Предобработка на всём файле, включая тест" },
        legacy_balanced: { en: "Earlier balanced training run", ru: "Прежний прогон со сбалансированными классами" },
        svm: { en: "Support-vector classifier", ru: "Метод опорных векторов" }
    },
    features: {
        "Wife's age": { en: "Woman's age", ru: "Возраст женщины" },
        "Wife_Age_Risk_35": { en: "Woman aged 35 or older", ru: "Женщина 35 лет или старше" },
        "Wife_Age_Risk_40": { en: "Woman aged 40 or older", ru: "Женщина 40 лет или старше" },
        "Average_Age": { en: "Average age of the couple", ru: "Средний возраст пары" },
        "Endo_Thin": { en: "Endometrium under 7 mm", ru: "Эндометрий тоньше 7 мм" },
        "Husband's age": { en: "Partner's age", ru: "Возраст партнёра" },
        "Has_Excellent": { en: "Has an excellent blastocyst", ru: "Есть отличная бластоциста" },
        "Multiple_Excellent": { en: "Several excellent blastocysts", ru: "Несколько отличных бластоцист" },
        "Endo_Optimal": { en: "Endometrium at least 8 mm", ru: "Эндометрий от 8 мм" },
        "BMI_Normal": { en: "BMI in the normal range", ru: "ИМТ в обычном диапазоне" },
        "AMH_Low": { en: "Low AMH", ru: "Низкий АМГ" },
        "Follicles_Good": { en: "At least 10 follicles", ru: "От 10 фолликулов" },
        "Quality_Ratio": { en: "Share of excellent embryos", ru: "Доля отличных эмбрионов" },
        "Total_Blastocysts": { en: "Total blastocysts", ru: "Всего бластоцист" }
    }
};

const RING = 2 * Math.PI * 52;
const state = {
    lang: "en",
    models: [],
    current: null,
    batchRows: [],
    batchFilter: "all",
    history: []
};

document.addEventListener("DOMContentLoaded", () => {
    if (!document.getElementById("case-form")) return;
    state.lang = localStorage.getItem("ivf-lang") || "en";
    state.history = JSON.parse(localStorage.getItem("ivf-history") || "[]");
    bindChrome();
    applyI18n();
    renderHistory();
    loadModels();
});

function t(key) {
    return (I18N[state.lang] && I18N[state.lang][key]) || I18N.en[key] || key;
}

function locale() {
    return state.lang === "ru" ? "ru-RU" : "en-GB";
}

function formatPercent(value) {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
    return new Intl.NumberFormat(locale(), { style: "percent", maximumFractionDigits: 1 }).format(Number(value));
}

function formatNumber(value) {
    if (value === null || value === undefined || value === "") return "—";
    return new Intl.NumberFormat(locale()).format(value);
}

function prettyAlgorithm(name) {
    if (!name) return "—";
    return String(name)
        .replace("_scale_pos_weight", "")
        .replace("_Improved", "")
        .replace("_SMOTE", "")
        .replace("_balanced", "")
        .replaceAll("_", " ");
}

function phrase(group, key) {
    const item = COPY[group][key];
    if (!item) return key || "—";
    return item[state.lang] || item.en;
}

function applyI18n() {
    document.documentElement.lang = state.lang;
    document.querySelectorAll("[data-i18n]").forEach((node) => {
        node.textContent = t(node.dataset.i18n);
    });
    document.querySelectorAll("[data-lang]").forEach((button) => {
        button.classList.toggle("is-active", button.dataset.lang === state.lang);
    });
    const closeButton = document.getElementById("close-settings");
    if (closeButton) closeButton.setAttribute("aria-label", t("close"));
    if (state.current) renderCurrent(false);
    if (state.last) paintResult(state.last.prediction, state.last.wife, state.last.husband);
    renderModelList();
    renderHistory();
    renderBatchTable();
}

function bindChrome() {
    document.querySelectorAll("[data-lang]").forEach((button) => {
        button.addEventListener("click", () => {
            state.lang = button.dataset.lang;
            localStorage.setItem("ivf-lang", state.lang);
            applyI18n();
        });
    });
    document.querySelectorAll("[data-view]").forEach((button) => {
        button.addEventListener("click", () => setView(button.dataset.view));
    });
    document.getElementById("open-settings").addEventListener("click", openSettings);
    document.getElementById("close-settings").addEventListener("click", closeSettings);
    document.getElementById("drawer-backdrop").addEventListener("click", closeSettings);
    document.addEventListener("keydown", (event) => {
        if (event.key === "Escape") closeSettings();
    });
    document.getElementById("case-form").addEventListener("submit", onPredict);
    document.getElementById("clear-form").addEventListener("click", () => {
        document.getElementById("case-form").reset();
        showError("form-error", "");
    });
    document.getElementById("clear-history").addEventListener("click", () => {
        state.history = [];
        localStorage.removeItem("ivf-history");
        renderHistory();
    });
    document.getElementById("batch-form").addEventListener("submit", onBatch);
    const fileInput = document.getElementById("csv_file");
    const dropzone = document.getElementById("batch-form");
    fileInput.addEventListener("change", () => {
        const chosen = fileInput.files[0];
        document.getElementById("file-name").textContent = chosen ? chosen.name : "";
    });
    ["dragover", "dragleave", "drop"].forEach((name) => {
        dropzone.addEventListener(name, (event) => {
            event.preventDefault();
            dropzone.classList.toggle("is-hot", name === "dragover");
            if (name === "drop" && event.dataTransfer.files.length) {
                fileInput.files = event.dataTransfer.files;
                document.getElementById("file-name").textContent = event.dataTransfer.files[0].name;
            }
        });
    });
    document.querySelectorAll("[data-filter]").forEach((button) => {
        button.addEventListener("click", () => {
            state.batchFilter = button.dataset.filter;
            document.querySelectorAll("[data-filter]").forEach((item) => {
                item.classList.toggle("is-active", item === button);
            });
            renderBatchTable();
        });
    });
}

function setView(name) {
    document.querySelectorAll("[data-view]").forEach((button) => {
        const active = button.dataset.view === name;
        button.classList.toggle("is-active", active);
        button.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll("[data-view-panel]").forEach((panel) => {
        const show = panel.dataset.viewPanel === name;
        panel.hidden = !show;
        panel.classList.toggle("is-visible", show);
    });
}

function openSettings() {
    document.getElementById("settings-drawer").hidden = false;
    document.getElementById("drawer-backdrop").hidden = false;
}

function closeSettings() {
    document.getElementById("settings-drawer").hidden = true;
    document.getElementById("drawer-backdrop").hidden = true;
}

async function loadModels() {
    const [listResponse, currentResponse] = await Promise.all([
        fetch("/api/models/list"),
        fetch("/api/models/current")
    ]);
    const list = await listResponse.json();
    const current = await currentResponse.json();
    state.models = list.models || [];
    state.current = current.model_info;
    renderModelList();
    renderCurrent(false);
}

function renderModelList() {
    const root = document.getElementById("model-list");
    if (!root) return;
    root.innerHTML = "";
    state.models.forEach((model) => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "model-card";
        button.setAttribute("role", "radio");
        const selected = state.current && state.current.key === model.key;
        button.classList.toggle("is-current", selected);
        button.setAttribute("aria-checked", selected ? "true" : "false");
        const names = COPY.models[model.key];
        const title = names ? names[state.lang][0] : model.name;
        const text = names ? names[state.lang][1] : model.description;
        button.innerHTML = `<span class="eyebrow">${model.version}</span><strong></strong><p></p>`;
        button.querySelector("strong").textContent = title;
        button.querySelector("p").textContent = text;
        button.addEventListener("click", () => switchModel(model.key));
        root.appendChild(button);
    });
}

async function switchModel(key) {
    if (state.current && state.current.key === key) return;
    const response = await fetch("/api/models/switch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_key: key })
    });
    const payload = await response.json();
    if (!response.ok || !payload.success) {
        showToast(payload.error || t("predictFailed"));
        return;
    }
    state.current = payload.model_info;
    state.models.forEach((model) => {
        model.is_current = model.key === key;
    });
    renderModelList();
    renderCurrent(true);
    showToast(t("switched"));
    if (state.lastPayload) await rescore();
}

async function rescore() {
    const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(state.lastPayload)
    });
    const body = await response.json();
    if (!response.ok || !body.prediction) return;
    const wife = state.lastPayload["Wife's age"];
    const husband = state.lastPayload["Husband's age"];
    state.last = { prediction: body.prediction, wife, husband };
    paintResult(body.prediction, wife, husband);
    rememberCase(body.prediction, wife, husband);
}

function renderCurrent(animate) {
    const info = state.current;
    if (!info) return;
    const ribbon = document.getElementById("ribbon");
    if (animate) {
        ribbon.classList.remove("is-refreshing");
        void ribbon.offsetWidth;
        ribbon.classList.add("is-refreshing");
    }
    const names = COPY.models[info.key];
    document.getElementById("ribbon-name").textContent = names ? names[state.lang][0] : info.name;
    document.getElementById("ribbon-version").textContent = info.version || "";
    const metrics = info.metrics || {};
    document.getElementById("stat-auc").textContent = formatPercent(metrics.roc_auc);
    document.getElementById("stat-f1").textContent = formatPercent(metrics.f1_score);
    document.getElementById("stat-acc").textContent = formatPercent(metrics.accuracy);
    document.getElementById("stat-recall").textContent = formatPercent(metrics.recall);
    renderDossier(info);
}

function dossierRow(label, value) {
    const row = document.createElement("div");
    const term = document.createElement("dt");
    const detail = document.createElement("dd");
    term.textContent = label;
    detail.textContent = value;
    row.append(term, detail);
    return row;
}

function renderDossier(info) {
    const list = document.getElementById("dossier-list");
    const profile = info.data_profile || {};
    const metrics = info.metrics || {};
    list.innerHTML = "";
    const balance = profile.failed == null
        ? "—"
        : `${formatNumber(profile.failed)} ${t("outcomeNo")} / ${formatNumber(profile.successful)} ${t("outcomeYes")}`;
    const rows = [
        [t("source"), profile.source_file || "—"],
        [t("records"), formatNumber(profile.records)],
        [t("balance"), balance],
        [t("features"), formatNumber(profile.features || metrics.features_count || metrics.features_used)],
        [t("split"), phrase("splits", profile.split_key)],
        [t("protocol"), phrase("protocols", profile.protocol_key)],
        [t("algorithm"), prettyAlgorithm(metrics.name)],
        [t("trainRows"), formatNumber(metrics.training_samples || metrics.training_records)],
        [t("testRows"), formatNumber(metrics.test_samples)]
    ];
    rows.forEach(([label, value]) => list.appendChild(dossierRow(label, value)));

    const drivers = document.getElementById("drivers");
    drivers.innerHTML = "";
    const features = info.top_features || [];
    if (!features.length) {
        const empty = document.createElement("li");
        empty.textContent = t("noDrivers");
        drivers.appendChild(empty);
        return;
    }
    const max = Math.max(...features.map((item) => item.importance), 0.0001);
    features.forEach((feature) => {
        const item = document.createElement("li");
        const known = COPY.features[feature.name];
        const label = known ? known[state.lang] : feature.name;
        item.innerHTML = `<div class="driver-name"><span></span><span></span></div><div class="bar"><span></span></div>`;
        item.querySelectorAll(".driver-name span")[0].textContent = label;
        item.querySelectorAll(".driver-name span")[1].textContent = formatPercent(feature.importance);
        drivers.appendChild(item);
        requestAnimationFrame(() => {
            item.querySelector(".bar span").style.width = `${Math.max(8, (feature.importance / max) * 100)}%`;
        });
    });
}

function numberOrNull(id) {
    const raw = document.getElementById(id).value.trim();
    if (raw === "") return null;
    const value = Number(raw);
    return Number.isFinite(value) ? value : null;
}

function showError(id, message) {
    const node = document.getElementById(id);
    node.hidden = !message;
    node.textContent = message || "";
}

async function onPredict(event) {
    event.preventDefault();
    showError("form-error", "");
    const wife = numberOrNull("wife_age");
    const husband = numberOrNull("husband_age");
    const wifeInput = document.getElementById("wife_age");
    const husbandInput = document.getElementById("husband_age");
    wifeInput.classList.toggle("is-invalid", wife === null);
    husbandInput.classList.toggle("is-invalid", husband === null);
    if (wife === null || husband === null) {
        showError("form-error", t("agesRequired"));
        return;
    }
    if (wife < 18 || wife > 55 || husband < 18 || husband > 80) {
        showError("form-error", t("ageRange"));
        return;
    }
    const button = document.getElementById("predict-button");
    button.disabled = true;
    const payload = {
        "Wife's age": wife,
        "Husband's age": husband,
        "amh": numberOrNull("amh"),
        "BMI": numberOrNull("bmi"),
        "Endometrial thickness on day of hCG": numberOrNull("endometrial_thickness"),
        "Number of follicles (ultrasound protocol)": numberOrNull("follicles"),
        "Mature blastocyst  Excellent and good (AA, AB, BA, BB)": numberOrNull("excellent_blastocysts"),
        "Mature blastocyst   Poor quality (CC, BC, CB, AC, CA)": numberOrNull("poor_blastocysts")
    };
    try {
        const response = await fetch("/api/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        });
        const body = await response.json();
        if (!response.ok || !body.prediction) throw new Error(body.error || "failed");
        state.lastPayload = payload;
        state.last = { prediction: body.prediction, wife, husband };
        paintResult(body.prediction, wife, husband);
        rememberCase(body.prediction, wife, husband);
    } catch (error) {
        showError("form-error", t("predictFailed"));
    } finally {
        button.disabled = false;
    }
}

function paintResult(prediction, wife, husband) {
    document.getElementById("stage-empty").hidden = true;
    const result = document.getElementById("stage-result");
    result.hidden = false;
    const stage = document.getElementById("stage");
    stage.classList.toggle("is-failure", prediction.prediction !== 1);
    const chance = prediction.success_probability;
    document.getElementById("result-percent").textContent = formatPercent(chance);
    document.getElementById("result-label").textContent = prediction.prediction === 1 ? t("callPregnancy") : t("callNone");
    const names = state.current && COPY.models[state.current.key];
    document.getElementById("result-model").textContent = names ? names[state.lang][0] : "";
    document.getElementById("result-detail").textContent = `${t("wifeAge")} ${formatNumber(wife)} · ${t("husbandAge")} ${formatNumber(husband)}`;
    document.getElementById("prob-success").textContent = formatPercent(prediction.success_probability);
    document.getElementById("prob-failure").textContent = formatPercent(prediction.failure_probability);
    const ring = document.getElementById("ring-value");
    ring.style.strokeDasharray = String(RING);
    ring.style.strokeDashoffset = String(RING);
    requestAnimationFrame(() => {
        ring.style.strokeDashoffset = String(RING * (1 - Number(chance || 0)));
    });
}

function rememberCase(prediction, wife, husband) {
    state.history.unshift({
        at: new Date().toISOString(),
        wife,
        husband,
        chance: prediction.success_probability,
        prediction: prediction.prediction,
        model: state.current ? state.current.key : ""
    });
    state.history = state.history.slice(0, 8);
    localStorage.setItem("ivf-history", JSON.stringify(state.history));
    renderHistory();
}

function renderHistory() {
    const section = document.getElementById("history-section");
    const list = document.getElementById("history-list");
    if (!section || !list) return;
    section.hidden = state.history.length === 0;
    list.innerHTML = "";
    state.history.forEach((item) => {
        const row = document.createElement("li");
        const when = new Date(item.at);
        const time = new Intl.DateTimeFormat(locale(), { hour: "2-digit", minute: "2-digit" }).format(when);
        const names = COPY.models[item.model];
        row.innerHTML = `<span class="history-prob"></span><span><strong></strong><br><small></small></span><span></span>`;
        row.querySelector(".history-prob").textContent = formatPercent(item.chance);
        row.querySelector("strong").textContent = item.prediction === 1 ? t("callPregnancy") : t("callNone");
        row.querySelector("small").textContent = names ? names[state.lang][0] : "";
        row.lastElementChild.textContent = `${time} · ${formatNumber(item.wife)}/${formatNumber(item.husband)}`;
        list.appendChild(row);
    });
}

async function onBatch(event) {
    event.preventDefault();
    showError("batch-error", "");
    const file = document.getElementById("csv_file").files[0];
    if (!file) {
        showError("batch-error", t("batchNeedFile"));
        return;
    }
    const data = new FormData();
    data.append("csv_file", file);
    const button = event.submitter;
    if (button) button.disabled = true;
    try {
        const response = await fetch("/upload_csv", {
            method: "POST",
            headers: { Accept: "application/json" },
            body: data
        });
        const body = await response.json();
        if (!response.ok || !body.success) {
            showError("batch-error", t(body.error) || t("batchFailed"));
            return;
        }
        state.batchRows = body.results || [];
        document.getElementById("batch-summary").hidden = false;
        document.getElementById("batch-table-wrap").hidden = false;
        document.getElementById("batch-total").textContent = formatNumber(body.statistics.total_cases);
        document.getElementById("batch-success").textContent = formatNumber(body.statistics.successful_predictions);
        document.getElementById("batch-failure").textContent = formatNumber(body.statistics.failed_predictions);
        document.getElementById("batch-errors").textContent = formatNumber(body.statistics.error_predictions);
        renderBatchTable();
    } catch (error) {
        showError("batch-error", t("batchFailed"));
    } finally {
        if (button) button.disabled = false;
    }
}

function renderBatchTable() {
    const body = document.getElementById("batch-body");
    if (!body) return;
    body.innerHTML = "";
    state.batchRows
        .filter((row) => state.batchFilter === "all" || String(row.prediction) === state.batchFilter)
        .forEach((row) => {
            const tr = document.createElement("tr");
            const call = row.prediction === 1 ? t("filterSuccess") : row.prediction === 0 ? t("filterFailure") : "—";
            const callClass = row.prediction === 1 ? "call-yes" : row.prediction === 0 ? "call-no" : "";
            tr.innerHTML = `<td></td><td></td><td></td><td class="${callClass}"></td><td></td>`;
            const cells = tr.children;
            cells[0].textContent = formatNumber(row.row_index);
            cells[1].textContent = formatNumber(row.wife_age);
            cells[2].textContent = formatNumber(row.husband_age);
            cells[3].textContent = call;
            cells[4].textContent = formatPercent(row.success_probability);
            body.appendChild(tr);
        });
}

function showToast(message) {
    const toast = document.getElementById("toast");
    toast.hidden = false;
    toast.textContent = message;
    clearTimeout(showToast.timer);
    showToast.timer = setTimeout(() => {
        toast.hidden = true;
    }, 2200);
}
