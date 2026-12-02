// Gradle init script for Claude Code cloud sessions: Maven Central rate-limits their shared egress IPs with
// HTTP 429, so read it through Google's public Maven Central mirror instead (no account, separate limits).
//
// Installed into ~/.gradle/init.d/ by scripts/install-gradle-mirror.sh (the .claude/settings.json SessionStart
// hook, cloud sessions only) and passed with --init-script by the cloud environment's dependency warm-up.
// Not used by CI or on contributors' machines.
//
// - Every mavenCentral() repository is pointed at the mirror.
// - The mirror is also put ahead of the Gradle Plugin Portal (an empty plugin repository list means the Portal),
//   because the Portal redirects Kotlin and other artifacts to repo.maven.apache.org.
// - Maven Central itself stays last, for anything the mirror does not have yet (e.g. a release minutes old).
val mirror = uri("https://maven-central.storage-download.googleapis.com/maven2/")
val central = uri("https://repo.maven.apache.org/maven2/")

fun RepositoryHandler.redirectCentral() =
    withType(MavenArtifactRepository::class.java).configureEach {
        if (url.host == "repo.maven.apache.org" && name != "MavenCentralFallback") setUrl(mirror)
    }

fun RepositoryHandler.useMirror(isPluginRepos: Boolean) {
    if (isPluginRepos && isEmpty()) gradlePluginPortal()
    if (none { it is MavenArtifactRepository && it.url == mirror }) {
        val repo = maven {
            name = "MavenCentralMirror"
            url = mirror
        }
        remove(repo)
        addFirst(repo)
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
    pluginManagement.repositories.useMirror(isPluginRepos = true)
    if (dependencyResolutionManagement.repositories.isNotEmpty()) {
        dependencyResolutionManagement.repositories.useMirror(isPluginRepos = false)
    }
}
