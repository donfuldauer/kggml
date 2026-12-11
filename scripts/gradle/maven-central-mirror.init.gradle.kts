// Gradle init script for Claude Code cloud sessions and GitHub Actions runners: Maven Central rate-limits their
// shared egress IPs with HTTP 429, so read it through a mirror instead.
//
// Installed into ~/.gradle/init.d/ by scripts/install-gradle-mirror.sh (the .claude/settings.json SessionStart hook
// in cloud sessions; scripts/ci/setup/linux.sh, macos.sh and windows.ps1 on GitHub Actions runners) and passed with
// --init-script by the cloud environment's dependency warm-up. Not used on contributors' machines.
//
// Repository order, first match wins:
// 1. Optional self-hosted mirror, KGGML_GRADLE_MIRROR_URL (e.g. a Reposilite repository proxying Maven Central,
//    Google Maven and the Gradle Plugin Portal). Used only while it answers: each build first sends one probe
//    request, and when the mirror is down (Cloudflare answers 5xx for a stopped origin, which would fail the
//    build instead of falling through) or rejects the credentials, the build skips it with a warning.
//    Credentials: in a cloud session the egress proxy adds them for the mirror's host, so set none. Elsewhere,
//    set KGGML_GRADLE_MIRROR_USER and KGGML_GRADLE_MIRROR_PASSWORD (sent as preemptive Basic auth).
// 2. Google's public Maven Central mirror (no account, separate rate limits). Every mavenCentral() repository is
//    pointed at it, and it is also put ahead of the Gradle Plugin Portal (an empty plugin repository list means
//    the Portal), because the Portal redirects Kotlin and other artifacts to repo.maven.apache.org.
// 3. The build's own repositories (Google Maven, the Plugin Portal, local ones).
// 4. Maven Central itself, last, for anything the mirrors do not have yet (e.g. a release minutes old).
import java.net.HttpURLConnection
import java.net.URI
import java.util.Base64

val googleMirror = uri("https://maven-central.storage-download.googleapis.com/maven2/")
val central = uri("https://repo.maven.apache.org/maven2/")

// A small artifact every proxy of Maven Central has; requesting it checks reachability and credentials.
val probePath = "junit/junit/4.13.2/junit-4.13.2.pom"

val selfHostedUrl: String? =
    System.getenv("KGGML_GRADLE_MIRROR_URL")?.trim()?.takeIf { it.isNotEmpty() }?.let { if (it.endsWith("/")) it else "$it/" }
val selfHostedUser: String? = System.getenv("KGGML_GRADLE_MIRROR_USER")?.takeIf { it.isNotEmpty() }
val selfHostedPassword: String? = System.getenv("KGGML_GRADLE_MIRROR_PASSWORD")?.takeIf { it.isNotEmpty() }

/** Probes the self-hosted mirror; a ValueSource so a configuration-cache hit still re-checks it on every build. */
abstract class SelfHostedMirrorProbe : ValueSource<String, SelfHostedMirrorProbe.Params> {
    interface Params : ValueSourceParameters {
        val url: Property<String>
        val path: Property<String>
    }

    // Returns "" when the mirror answered 2xx/3xx, else a short reason for the warning.
    override fun obtain(): String =
        try {
            val conn = URI(parameters.url.get() + parameters.path.get()).toURL().openConnection() as HttpURLConnection
            conn.requestMethod = "HEAD"
            conn.connectTimeout = 5_000
            conn.readTimeout = 10_000
            val user = System.getenv("KGGML_GRADLE_MIRROR_USER")
            val password = System.getenv("KGGML_GRADLE_MIRROR_PASSWORD")
            if (!user.isNullOrEmpty() && !password.isNullOrEmpty()) {
                val token = Base64.getEncoder().encodeToString("$user:$password".toByteArray())
                conn.setRequestProperty("Authorization", "Basic $token")
            }
            try {
                val code = conn.responseCode
                if (code in 200..399) "" else "HTTP $code"
            } finally {
                conn.disconnect()
            }
        } catch (e: Exception) {
            e.javaClass.simpleName + (e.message?.let { ": $it" } ?: "")
        }
}

fun RepositoryHandler.redirectCentral() =
    withType(MavenArtifactRepository::class.java).configureEach {
        if (url.host == "repo.maven.apache.org" && name != "MavenCentralFallback") setUrl(googleMirror)
    }

fun RepositoryHandler.addFirstOnce(
    repoName: String,
    repoUrl: URI,
    configure: MavenArtifactRepository.() -> Unit = {},
) {
    if (findByName(repoName) != null) return
    val repo =
        maven {
            name = repoName
            url = repoUrl
            configure()
        }
    remove(repo)
    addFirst(repo)
}

fun RepositoryHandler.useMirrors(
    isPluginRepos: Boolean,
    selfHosted: URI?,
) {
    if (isPluginRepos && isEmpty()) gradlePluginPortal()
    // addFirst in reverse order: the self-hosted mirror ends up ahead of Google's.
    if (none { it is MavenArtifactRepository && it.url == googleMirror }) addFirstOnce("MavenCentralMirror", googleMirror)
    if (selfHosted != null) {
        addFirstOnce("KggmlSelfHostedMirror", selfHosted) {
            if (selfHostedUser != null && selfHostedPassword != null) {
                credentials {
                    username = selfHostedUser
                    password = selfHostedPassword
                }
                authentication { create<BasicAuthentication>("basic") }
            }
        }
    }
    if (findByName("MavenCentralFallback") == null) {
        maven {
            name = "MavenCentralFallback"
            url = central
        }
    }
}

beforeSettings {
    pluginManagement.repositories.redirectCentral()
    dependencyResolutionManagement.repositories.redirectCentral()
}

settingsEvaluated {
    val selfHosted: URI? =
        selfHostedUrl?.let { url ->
            val failure =
                providers
                    .of(SelfHostedMirrorProbe::class.java) {
                        parameters.url.set(url)
                        parameters.path.set(probePath)
                    }.get()
            if (failure.isEmpty()) {
                uri(url)
            } else {
                logger.warn("kggml: self-hosted Maven mirror $url unavailable ($failure); using Google's Maven Central mirror.")
                null
            }
        }
    pluginManagement.repositories.useMirrors(isPluginRepos = true, selfHosted = selfHosted)
    if (dependencyResolutionManagement.repositories.isNotEmpty()) {
        dependencyResolutionManagement.repositories.useMirrors(isPluginRepos = false, selfHosted = selfHosted)
    }
}
