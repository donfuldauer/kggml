<#-- Kggml's copy of Dokka's includes/page_metadata.ftl (Dokka 2.3.0), the <head> metadata of every page: Dokka's SVG
     favicon (replaced by docs/api/images/logo-icon.svg), with its proper type, plus a PNG favicon and an Apple touch
     icon for browsers without SVG favicons, and link-preview (Open Graph / Twitter card) tags. The preview image needs an
     absolute URL: the newest release's site on GitHub Pages (.github/workflows/api-docs.yml). -->
<#macro display>
    <title>${pageName}</title>
    <@template_cmd name="pathToRoot">
    <link href="${pathToRoot}images/logo-icon.svg" rel="icon" type="image/svg+xml">
    <link href="${pathToRoot}images/favicon-32.png" rel="icon" type="image/png" sizes="32x32">
    <link href="${pathToRoot}images/apple-touch-icon.png" rel="apple-touch-icon" sizes="180x180">
    </@template_cmd>
    <meta name="description" content="Kggml API reference: on-device AI (whisper.cpp, llama.cpp, stable-diffusion.cpp) for Kotlin Multiplatform.">
    <meta property="og:type" content="website">
    <meta property="og:site_name" content="Kggml API reference">
    <meta property="og:title" content="${pageName?replace('&', '&amp;')?replace('"', '&quot;')?replace('<', '&lt;')} · Kggml">
    <meta property="og:description" content="On-device AI for Kotlin Multiplatform: whisper.cpp, llama.cpp and stable-diffusion.cpp on Android, iOS and JVM desktop.">
    <meta property="og:image" content="https://donfuldauer.github.io/kggml/images/kggml-social.png">
    <meta property="og:image:width" content="1280">
    <meta property="og:image:height" content="640">
    <meta property="og:image:alt" content="Kggml: on-device AI for Kotlin Multiplatform">
    <meta name="twitter:card" content="summary_large_image">
</#macro>
