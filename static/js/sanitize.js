/** Shared browser escaping helpers for dataset- and model-generated content. */
(function () {
  function escapeHtml(value) {
    return String(value ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function safeMarkdown(value) {
    const text = String(value ?? '');
    if (window.marked && window.DOMPurify) {
      return window.DOMPurify.sanitize(window.marked.parse(text));
    }
    // A failed CDN must degrade to plain text, never unsanitized HTML.
    return escapeHtml(text).replace(/\n/g, '<br>');
  }

  window.escapeHtml = escapeHtml;
  window.safeMarkdown = safeMarkdown;
})();
