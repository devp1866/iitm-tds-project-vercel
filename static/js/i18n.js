/**
 * static/js/i18n.js — Autolysis v2
 * Lightweight i18n dictionary, RTL layout switching (Arabic), and locale-aware
 * Intl number/percent/date formatting.
 */
(function () {
  'use strict';

  const STORAGE_KEY = 'autolysis_lang';

  const LOCALES = {
    en: 'en-US',
    es: 'es-ES',
    hi: 'hi-IN',
    fr: 'fr-FR',
    de: 'de-DE',
    pt: 'pt-BR',
    ar: 'ar-SA',
  };

  const TRANSLATIONS = {
    en: {
      nav_home: 'Home',
      nav_about: 'About',
      nav_signin: 'Sign in',
      nav_signout: 'Sign out',
      nav_new_session: 'New Session',
      hero_eyebrow: 'AI-Powered Analysis',
      hero_sub: 'Upload your dataset and let Autolysis do the rest — statistical analysis, interactive charts, ML anomaly detection, and AI-generated insights in seconds.',
      upload_title: 'Drop your dataset here',
      upload_sub: 'or click to browse your files',
      clean_title: '✨ Auto-clean data before analysis',
      clean_desc: 'Drops near-empty columns, fills missing values with median, parses dates',
      sample_prompt: 'No file handy?',
      sample_btn: 'Try Sample Dataset (SaaS Orders)',
      progress_title: 'Analyzing Your Data',
      progress_sub: 'Sit tight — this usually takes 15–45 seconds',
      progress_cancel: 'Cancel analysis',
      btn_copy: 'Copy',
      btn_cleaned_csv: 'Cleaned CSV',
      btn_download_pdf: 'Download PDF',
      tab_report: 'Report',
      tab_charts: 'Charts',
      tab_anomalies: 'Anomalies',
      tab_stats: 'Column Stats',
      preview_title: '📋 Dataset Preview',
      preview_start: 'Start Analysis',
      preview_pick_other: 'Pick different file',
      chat_subtitle: 'Ask about your data',
      chat_welcome_title: 'Ask AI about your data',
      chat_welcome_sub: 'I can find patterns, explain anomalies, suggest insights, and run exact calculations on your dataset.',
      chat_try_asking: 'Try asking',
      chat_placeholder: 'Ask anything about your data...',
      chat_hint: 'Enter to send · Shift+Enter for newline',
      footer_privacy: 'Privacy & Terms',
    },
    es: {
      nav_home: 'Inicio',
      nav_about: 'Acerca de',
      nav_signin: 'Iniciar sesión',
      nav_new_session: 'Nueva sesión',
      hero_eyebrow: 'Análisis con IA',
      hero_sub: 'Sube tu conjunto de datos y deja que Autolysis haga el resto: estadística, gráficos interactivos, anomalías ML e informes con IA en segundos.',
      upload_title: 'Suelta tu conjunto de datos aquí',
      upload_sub: 'o haz clic para seleccionar un archivo',
      clean_title: '✨ Limpieza automática antes del análisis',
      clean_desc: 'Elimina columnas casi vacías, imputa valores faltantes con la mediana y detecta fechas',
      sample_prompt: '¿Sin archivo a mano?',
      sample_btn: 'Probar conjunto de ejemplo (SaaS)',
      progress_title: 'Analizando tus datos',
      progress_sub: 'Espera un momento — suele tardar 15–45 segundos',
      progress_cancel: 'Cancelar análisis',
      btn_copy: 'Copiar',
      btn_cleaned_csv: 'CSV limpio',
      btn_download_pdf: 'Descargar PDF',
      tab_report: 'Informe',
      tab_charts: 'Gráficos',
      tab_anomalies: 'Anomalías',
      tab_stats: 'Estadísticas',
      preview_title: '📋 Vista previa de datos',
      preview_start: 'Iniciar análisis',
      preview_pick_other: 'Elegir otro archivo',
      chat_subtitle: 'Pregunta sobre tus datos',
      chat_welcome_title: 'Pregunta a la IA sobre tus datos',
      chat_welcome_sub: 'Puedo encontrar patrones, explicar anomalías y calcular métricas exactas sobre tu dataset.',
      chat_try_asking: 'Prueba preguntar',
      chat_placeholder: 'Pregunta lo que quieras sobre tus datos...',
      chat_hint: 'Enter para enviar · Shift+Enter nueva línea',
      footer_privacy: 'Privacidad y Términos',
    },
    hi: {
      nav_home: 'होम',
      nav_about: 'परिचय',
      nav_signin: 'साइन इन',
      nav_new_session: 'नया सत्र',
      hero_eyebrow: 'AI-संचालित डेटा विश्लेषण',
      hero_sub: 'अपना डेटासेट अपलोड करें और बाकी Autolysis पर छोड़ दें — सांख्यिकी, इंटरैक्टिव चार्ट, ML विसंगति पहचान और AI रिपोर्ट सेकंडों में।',
      upload_title: 'अपना डेटासेट यहाँ ड्रॉप करें',
      upload_sub: 'या फ़ाइल चुनने के लिए क्लिक करें',
      clean_title: '✨ विश्लेषण से पहले ऑटो-क्लीन करें',
      clean_desc: 'लगभग खाली कॉलम हटाता है, खाली मान माध्यिका से भरता है और दिनांक पार्स करता है',
      sample_prompt: 'कोई फ़ाइल तैयार नहीं?',
      sample_btn: 'सैंपल डेटासेट आज़माएँ (SaaS)',
      progress_title: 'आपके डेटा का विश्लेषण हो रहा है',
      progress_sub: 'कृपया प्रतीक्षा करें — आमतौर पर 15–45 सेकंड लगते हैं',
      progress_cancel: 'विश्लेषण रद्द करें',
      btn_copy: 'कॉपी',
      btn_cleaned_csv: 'क्लीन CSV',
      btn_download_pdf: 'PDF डाउनलोड',
      tab_report: 'रिपोर्ट',
      tab_charts: 'चार्ट',
      tab_anomalies: 'विसंगतियाँ',
      tab_stats: 'कॉलम आँकड़े',
      preview_title: '📋 डेटासेट पूर्वावलोकन',
      preview_start: 'विश्लेषण शुरू करें',
      preview_pick_other: 'दूसरी फ़ाइल चुनें',
      chat_subtitle: 'अपने डेटा के बारे में पूछें',
      chat_welcome_title: 'अपने डेटा के बारे में AI से पूछें',
      chat_welcome_sub: 'मैं पैटर्न खोज सकता हूँ, विसंगतियाँ समझा सकता हूँ और सटीक गणना कर सकता हूँ।',
      chat_try_asking: 'पूछकर देखें',
      chat_placeholder: 'अपने डेटा के बारे में कुछ भी पूछें...',
      chat_hint: 'भेजने के लिए Enter · नई पंक्ति के लिए Shift+Enter',
      footer_privacy: 'गोपनीयता और शर्तें',
    },
    fr: {
      nav_home: 'Accueil',
      nav_about: 'À propos',
      nav_signin: 'Connexion',
      nav_new_session: 'Nouvelle session',
      hero_eyebrow: 'Analyse propulsée par l’IA',
      hero_sub: 'Importez votre jeu de données et laissez Autolysis agir — statistiques, graphiques interactifs, détection d’anomalies ML et synthèse IA.',
      upload_title: 'Déposez votre fichier ici',
      upload_sub: 'ou cliquez pour parcourir vos fichiers',
      clean_title: '✨ Nettoyage automatique avant analyse',
      clean_desc: 'Supprime les colonnes quasi vides, impute par la médiane et analyse les dates',
      sample_prompt: 'Pas de fichier sous la main ?',
      sample_btn: 'Essayer le jeu d’exemple (SaaS)',
      progress_title: 'Analyse en cours',
      progress_sub: 'Patientez — cela prend généralement 15 à 45 secondes',
      progress_cancel: 'Annuler l’analyse',
      btn_copy: 'Copier',
      btn_cleaned_csv: 'CSV nettoyé',
      btn_download_pdf: 'Télécharger PDF',
      tab_report: 'Rapport',
      tab_charts: 'Graphiques',
      tab_anomalies: 'Anomalies',
      tab_stats: 'Statistiques',
      preview_title: '📋 Aperçu du jeu de données',
      preview_start: 'Lancer l’analyse',
      preview_pick_other: 'Choisir un autre fichier',
      chat_subtitle: 'Interrogez vos données',
      chat_welcome_title: 'Posez vos questions à l’IA',
      chat_welcome_sub: 'Je peux repérer des tendances, expliquer les anomalies et calculer des métriques précises.',
      chat_try_asking: 'Exemples de questions',
      chat_placeholder: 'Posez une question sur vos données...',
      chat_hint: 'Entrée pour envoyer · Maj+Entrée nouvelle ligne',
      footer_privacy: 'Confidentialité & Conditions',
    },
    de: {
      nav_home: 'Startseite',
      nav_about: 'Über uns',
      nav_signin: 'Anmelden',
      nav_new_session: 'Neue Sitzung',
      hero_eyebrow: 'KI-gestützte Datenanalyse',
      hero_sub: 'Laden Sie Ihren Datensatz hoch — Autolysis liefert Statistik, interaktive Diagramme, ML-Anomalieerkennung und KI-Berichte in Sekunden.',
      upload_title: 'Datensatz hier ablegen',
      upload_sub: 'oder klicken, um Datei auszuwählen',
      clean_title: '✨ Daten vor Analyse bereinigen',
      clean_desc: 'Entfernt fast leere Spalten, füllt fehlende Werte mit dem Median, erkennt Daten',
      sample_prompt: 'Keine Datei parat?',
      sample_btn: 'Beispieldatensatz testen (SaaS)',
      progress_title: 'Daten werden analysiert',
      progress_sub: 'Bitte warten — dauert meist 15–45 Sekunden',
      progress_cancel: 'Analyse abbrechen',
      btn_copy: 'Kopieren',
      btn_cleaned_csv: 'Bereinigte CSV',
      btn_download_pdf: 'PDF herunterladen',
      tab_report: 'Bericht',
      tab_charts: 'Diagramme',
      tab_anomalies: 'Anomalien',
      tab_stats: 'Spaltenstatistik',
      preview_title: '📋 Datensatz-Vorschau',
      preview_start: 'Analyse starten',
      preview_pick_other: 'Andere Datei wählen',
      chat_subtitle: 'Fragen zu Ihren Daten',
      chat_welcome_title: 'KI zu Ihren Daten fragen',
      chat_welcome_sub: 'Ich finde Muster, erkläre Ausreißer und berechne exakte Kennzahlen.',
      chat_try_asking: 'Beispielfragen',
      chat_placeholder: 'Fragen Sie etwas zu Ihren Daten...',
      chat_hint: 'Enter zum Senden · Shift+Enter neue Zeile',
      footer_privacy: 'Datenschutz & Bedingungen',
    },
    pt: {
      nav_home: 'Início',
      nav_about: 'Sobre',
      nav_signin: 'Entrar',
      nav_new_session: 'Nova sessão',
      hero_eyebrow: 'Análise com IA',
      hero_sub: 'Envie seu conjunto de dados e deixe a Autolysis cuidar do resto — estatísticas, gráficos interativos, anomalias ML e insights de IA em segundos.',
      upload_title: 'Solte seu arquivo aqui',
      upload_sub: 'ou clique para selecionar no computador',
      clean_title: '✨ Limpeza automática antes da análise',
      clean_desc: 'Remove colunas quase vazias, preenche faltantes com mediana e interpreta datas',
      sample_prompt: 'Sem arquivo no momento?',
      sample_btn: 'Testar dataset de exemplo (SaaS)',
      progress_title: 'Analisando seus dados',
      progress_sub: 'Aguarde — normalmente leva 15–45 segundos',
      progress_cancel: 'Cancelar análise',
      btn_copy: 'Copiar',
      btn_cleaned_csv: 'CSV limpo',
      btn_download_pdf: 'Baixar PDF',
      tab_report: 'Relatório',
      tab_charts: 'Gráficos',
      tab_anomalies: 'Anomalias',
      tab_stats: 'Estatísticas',
      preview_title: '📋 Pré-visualização',
      preview_start: 'Iniciar análise',
      preview_pick_other: 'Escolher outro arquivo',
      chat_subtitle: 'Pergunte sobre seus dados',
      chat_welcome_title: 'Pergunte à IA sobre seus dados',
      chat_welcome_sub: 'Posso encontrar padrões, explicar anomalias e calcular métricas exatas.',
      chat_try_asking: 'Sugestões',
      chat_placeholder: 'Pergunte qualquer coisa sobre seus dados...',
      chat_hint: 'Enter para enviar · Shift+Enter nova linha',
      footer_privacy: 'Privacidade e Termos',
    },
    ar: {
      nav_home: 'الرئيسية',
      nav_about: 'حول',
      nav_signin: 'تسجيل الدخول',
      nav_new_session: 'جلسة جديدة',
      hero_eyebrow: 'تحليل مدعوم بالذكاء الاصطناعي',
      hero_sub: 'ارفع ملف البيانات ودع Autolysis تتولى الباقي — إحصائيات، رسوم بيانية تفاعلية، كشف الشذوذ وتقارير ذكية في ثوانٍ.',
      upload_title: 'أسقط ملف البيانات هنا',
      upload_sub: 'أو انقر لاختيار ملف من جهازك',
      clean_title: '✨ تنظيف تلقائي قبل التحليل',
      clean_desc: 'يحذف الأعمدة شبه الفارغة، يملأ القيم المفقودة بالوسيط ويحلل التواريخ',
      sample_prompt: 'لا تملك ملفاً حالياً؟',
      sample_btn: 'جرّب بيانات نموذجية (SaaS)',
      progress_title: 'جارٍ تحليل البيانات',
      progress_sub: 'يرجى الانتظار — يستغرق عادة 15 إلى 45 ثانية',
      progress_cancel: 'إلغاء التحليل',
      btn_copy: 'نسخ',
      btn_cleaned_csv: 'CSV منظّف',
      btn_download_pdf: 'تنزيل PDF',
      tab_report: 'التقرير',
      tab_charts: 'الرسوم البيانية',
      tab_anomalies: 'القيم الشاذة',
      tab_stats: 'إحصائيات الأعمدة',
      preview_title: '📋 معاينة البيانات',
      preview_start: 'بدء التحليل',
      preview_pick_other: 'اختر ملفاً آخر',
      chat_subtitle: 'اسأل عن بياناتك',
      chat_welcome_title: 'اسأل الذكاء الاصطناعي عن بياناتك',
      chat_welcome_sub: 'يمكنني اكتشاف الأنماط وشرح الشذوذ وإجراء حسابات دقيقة على بياناتك.',
      chat_try_asking: 'جرّب أن تسأل',
      chat_placeholder: 'اسأل أي شيء عن بياناتك...',
      chat_hint: 'Enter للإرسال · Shift+Enter لسطر جديد',
      footer_privacy: 'الخصوصية والشروط',
    },
  };

  let _lang = 'en';

  function _detectInitialLang() {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved && TRANSLATIONS[saved]) return saved;
    } catch {}
    const navLang = (navigator.language || 'en').slice(0, 2).toLowerCase();
    return TRANSLATIONS[navLang] ? navLang : 'en';
  }

  function getLang() {
    return _lang;
  }

  function getLocale() {
    return LOCALES[_lang] || 'en-US';
  }

  function t(key) {
    const table = TRANSLATIONS[_lang] || TRANSLATIONS.en;
    return table[key] || TRANSLATIONS.en[key] || key;
  }

  function applyTranslations() {
    document.querySelectorAll('[data-i18n]').forEach(el => {
      const key = el.getAttribute('data-i18n');
      if (key) el.textContent = t(key);
    });
    document.querySelectorAll('[data-i18n-placeholder]').forEach(el => {
      const key = el.getAttribute('data-i18n-placeholder');
      if (key) el.setAttribute('placeholder', t(key));
    });
    document.querySelectorAll('[data-i18n-aria]').forEach(el => {
      const key = el.getAttribute('data-i18n-aria');
      if (key) el.setAttribute('aria-label', t(key));
    });
  }

  function setLang(lang) {
    _lang = TRANSLATIONS[lang] ? lang : 'en';
    try { localStorage.setItem(STORAGE_KEY, _lang); } catch {}
    document.documentElement.lang = _lang;
    document.documentElement.dir = _lang === 'ar' ? 'rtl' : 'ltr';
    const sel = document.getElementById('lang-select');
    if (sel && sel.value !== _lang) sel.value = _lang;
    applyTranslations();
  }

  function formatNumber(val, opts = { maximumFractionDigits: 3 }) {
    if (val === null || val === undefined) return '\u2014';
    if (typeof val === 'number') {
      if (Number.isNaN(val) || !Number.isFinite(val)) return '\u2014';
      try {
        return new Intl.NumberFormat(getLocale(), opts).format(val);
      } catch {
        return val.toLocaleString(undefined, opts);
      }
    }
    return String(val);
  }

  function formatPercent(pct) {
    if (pct === null || pct === undefined || Number.isNaN(Number(pct))) return '\u2014';
    try {
      return new Intl.NumberFormat(getLocale(), {
        style: 'percent',
        maximumFractionDigits: 2,
      }).format(Number(pct) / 100);
    } catch {
      return `${pct}%`;
    }
  }

  function formatDateTime(iso) {
    if (!iso) return '';
    try {
      return new Intl.DateTimeFormat(getLocale(), {
        dateStyle: 'medium',
        timeStyle: 'short',
      }).format(new Date(iso));
    } catch {
      return new Date(iso).toLocaleString();
    }
  }

  document.addEventListener('DOMContentLoaded', () => {
    const initial = _detectInitialLang();
    setLang(initial);
    const sel = document.getElementById('lang-select');
    if (sel) {
      sel.addEventListener('change', () => setLang(sel.value));
    }
  });

  window.I18N = {
    getLang,
    getLocale,
    setLang,
    t,
    applyTranslations,
    formatNumber,
    formatPercent,
    formatDateTime,
  };
})();
