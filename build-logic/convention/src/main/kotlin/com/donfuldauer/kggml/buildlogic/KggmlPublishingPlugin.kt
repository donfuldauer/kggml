package com.donfuldauer.kggml.buildlogic

import java.io.File
import org.gradle.api.Plugin
import org.gradle.api.Project
import org.gradle.api.credentials.PasswordCredentials
import org.gradle.api.publish.PublishingExtension
import org.gradle.api.publish.maven.MavenPublication
import org.gradle.api.publish.maven.tasks.AbstractPublishToMaven
import org.gradle.jvm.tasks.Jar
import org.gradle.kotlin.dsl.configure
import org.gradle.kotlin.dsl.register
import org.gradle.kotlin.dsl.withType
import org.gradle.plugins.signing.Sign
import org.gradle.plugins.signing.SigningExtension
import org.jetbrains.dokka.gradle.DokkaExtension
import org.jetbrains.dokka.gradle.engine.parameters.KotlinPlatform
import org.jetbrains.dokka.gradle.engine.plugins.DokkaHtmlPluginParameters
import org.jetbrains.dokka.gradle.tasks.DokkaGenerateTask

/**
 * `kggml.publishing` — applies `maven-publish`, assigns the `com.donfuldauer` group and the
 * shared SDK version, and stamps consistent POM metadata (MIT license, SCM, developer) onto
 * every Maven publication of the module.
 *
 * Also registers two build-local repositories:
 * - `kggmlVerification` (`build/kggml-verification-repo`): the BOM consumer-resolution check and `:docs-snippets`
 *   resolve artifacts from it exactly as an external consumer would.
 * - `kggmlStaging` (`build/kggml-staging-repo`): what `scripts/ci/stage-release.sh` bundles for Maven Central.
 *
 * With `-Pkggml.publishSnapshots=true` it also registers `kggmlSnapshots`, the Central Portal snapshot repository
 * (`-Pkggml.snapshotsUrl` overrides its URL), which `scripts/ci/publish-snapshot.sh` publishes the nightly
 * `-SNAPSHOT` to. Its credentials are the Gradle properties `kggmlSnapshotsUsername` / `kggmlSnapshotsPassword`
 * (a Central Portal user token), and a version without `-SNAPSHOT` fails the build.
 *
 * Library modules (Kotlin Multiplatform) also get the Dokka API reference (issue #153): `dokkaGenerate` renders the
 * module's KDoc to HTML (`build/dokka/html`), with the module's `Module.md` as its overview page, source links to the
 * `v<VERSION_NAME>` tag on GitHub (`main` for a `-SNAPSHOT`), `@InternalKggmlApi` declarations hidden and undocumented
 * public declarations reported. The root build aggregates every module into one site. With `-Pkggml.dokkaVerify=true` the Dokka tasks
 * always run (never up to date or from the build cache), so `scripts/ci/verify-api-docs.sh` sees every warning.
 *
 * Maven Central requirements are met for every publication:
 * - a `-javadoc.jar`, one per publication so each gets its own signature: the module's Dokka HTML for library
 *   modules, a README pointing to the KDoc otherwise (the BOM has `pom` packaging and gets none);
 * - PGP signatures (`.asc`) via the `signing` plugin with an in-memory ASCII-armored key from the Gradle
 *   properties `signingInMemoryKey`, `signingInMemoryKeyPassword` and optional `signingInMemoryKeyId`
 *   (`ORG_GRADLE_PROJECT_<name>` in CI). With `-Pkggml.release=true` a missing key fails the build instead of
 *   publishing unsigned artifacts.
 */
public class KggmlPublishingPlugin : Plugin<Project> {
    override fun apply(target: Project): Unit = with(target) {
        pluginManager.apply("maven-publish")

        group = requiredProperty("GROUP")
        version = requiredProperty("VERSION_NAME")

        val pomUrl = requiredProperty("POM_URL")
        val licenseName = requiredProperty("POM_LICENSE_NAME")
        val licenseUrl = requiredProperty("POM_LICENSE_URL")
        val scmConnection = requiredProperty("POM_SCM_CONNECTION")
        val scmDevConnection = requiredProperty("POM_SCM_DEV_CONNECTION")
        val developerId = requiredProperty("POM_DEVELOPER_ID")
        val developerName = requiredProperty("POM_DEVELOPER_NAME")
        val developerUrl = requiredProperty("POM_DEVELOPER_URL")
        val verificationRepo = rootProject.layout.buildDirectory.dir("kggml-verification-repo")
        val stagingRepo = rootProject.layout.buildDirectory.dir("kggml-staging-repo")
        val release = providers.gradleProperty(RELEASE_PROPERTY).map(String::toBoolean).getOrElse(false)
        val signingKey = providers.gradleProperty("signingInMemoryKey").orNull?.takeIf { it.isNotBlank() }
        val signingKeyId = providers.gradleProperty("signingInMemoryKeyId").orNull?.takeIf { it.isNotBlank() }
        val signingPassword = providers.gradleProperty("signingInMemoryKeyPassword").orNull ?: ""
        val publishSnapshots = providers.gradleProperty(PUBLISH_SNAPSHOTS_PROPERTY)
            .map(String::toBoolean).getOrElse(false)
        val snapshotsUrl = providers.gradleProperty(SNAPSHOTS_URL_PROPERTY).getOrElse(CENTRAL_SNAPSHOTS_URL)
        if (publishSnapshots && !version.toString().endsWith(SNAPSHOT_SUFFIX)) {
            throw org.gradle.api.GradleException(
                "-P$PUBLISH_SNAPSHOTS_PROPERTY=true needs a $SNAPSHOT_SUFFIX VERSION_NAME (got $version).",
            )
        }
        if (release && signingKey == null) {
            throw org.gradle.api.GradleException(
                "-P$RELEASE_PROPERTY=true needs a PGP key: set signingInMemoryKey (ORG_GRADLE_PROJECT_signingInMemoryKey).",
            )
        }

        pluginManager.withPlugin("org.jetbrains.kotlin.multiplatform") {
            configureDokka(pomUrl)
        }

        extensions.configure<PublishingExtension> {
            repositories {
                maven {
                    name = VERIFICATION_REPOSITORY_NAME
                    url = uri(verificationRepo)
                }
                maven {
                    name = STAGING_REPOSITORY_NAME
                    url = uri(stagingRepo)
                }
                if (publishSnapshots) {
                    maven {
                        name = SNAPSHOTS_REPOSITORY_NAME
                        url = uri(snapshotsUrl)
                        credentials(PasswordCredentials::class.java)
                        mavenContent { snapshotsOnly() }
                    }
                }
            }
            val javadocReadme = tasks.register(JAVADOC_README_TASK) {
                description = "Writes the README placed in every javadoc jar of this project."
                val out = layout.buildDirectory.dir("kggml-javadoc/content")
                val text = "API documentation for ${project.name} is the KDoc in the -sources.jar of this " +
                    "artifact and at $pomUrl.\n"
                inputs.property("text", text)
                outputs.dir(out)
                doLast {
                    out.get().file("README.txt").asFile.apply {
                        parentFile.mkdirs()
                        writeText(text)
                    }
                }
            }
            publications.withType<MavenPublication>().configureEach {
                val publicationName = name
                // A java-platform BOM has `pom` packaging: Central requires no javadoc/sources jar for it.
                if (!project.plugins.hasPlugin("java-platform")) {
                    val javadocJar = tasks.register<Jar>("${publicationName}JavadocJar") {
                        description = "Builds the javadoc jar Maven Central requires for the $publicationName publication."
                        archiveBaseName.set("${project.name}-$publicationName")
                        archiveClassifier.set("javadoc")
                        destinationDirectory.set(layout.buildDirectory.dir("kggml-javadoc/$publicationName"))
                        if (project.plugins.hasPlugin(DOKKA_PLUGIN_ID)) {
                            from(tasks.named(DOKKA_HTML_TASK))
                        } else {
                            from(javadocReadme)
                        }
                    }
                    artifact(javadocJar)
                }
                pom {
                    name.set(provider { "${project.name}${if (artifactId != project.name) " ($artifactId)" else ""}" })
                    description.set(provider { project.description ?: "Kggml ${project.name}" })
                    url.set(pomUrl)
                    inceptionYear.set("2026")
                    licenses {
                        license {
                            name.set(licenseName)
                            url.set(licenseUrl)
                            distribution.set("repo")
                        }
                    }
                    developers {
                        developer {
                            id.set(developerId)
                            name.set(developerName)
                            url.set(developerUrl)
                        }
                    }
                    scm {
                        url.set(pomUrl)
                        connection.set(scmConnection)
                        developerConnection.set(scmDevConnection)
                    }
                }
            }
        }

        if (signingKey != null) {
            pluginManager.apply("signing")
            extensions.configure<SigningExtension> {
                if (signingKeyId != null) {
                    useInMemoryPgpKeys(signingKeyId, signingKey, signingPassword)
                } else {
                    useInMemoryPgpKeys(signingKey, signingPassword)
                }
                sign(extensions.getByType(PublishingExtension::class.java).publications)
            }
            // KMP publications share task outputs (e.g. the root module metadata), so Gradle's implicit-dependency
            // validation needs every publish task to run after every signing task of the project.
            tasks.withType<AbstractPublishToMaven>().configureEach { dependsOn(tasks.withType<Sign>()) }
        }
    }

    /** Applies Dokka to a library module: see the class KDoc. */
    private fun Project.configureDokka(pomUrl: String) {
        pluginManager.apply(DOKKA_PLUGIN_ID)
        val moduleDoc = file("Module.md")
        val sourceRef = if (version.toString().endsWith(SNAPSHOT_SUFFIX)) "main" else "v$version"
        val brandingAssets: List<File> = DOKKA_BRANDING_ASSETS.map(rootDir::resolve)
        val brandingStylesheet: File = rootDir.resolve(DOKKA_BRANDING_STYLESHEET)
        val brandingTemplates: File = rootDir.resolve(DOKKA_BRANDING_TEMPLATES)
        // Read now (a configuration input): a provider of another project's file cannot be stored in the configuration cache.
        val footer: String =
            providers.fileContents(rootProject.layout.projectDirectory.file(DOKKA_BRANDING_FOOTER)).asText.get().trim()
        extensions.configure<DokkaExtension> {
            dokkaSourceSets.configureEach {
                if (moduleDoc.isFile) includes.from(moduleDoc)
                reportUndocumented.set(true)
                suppressAnnotatedWith.add(INTERNAL_API_ANNOTATION)
                // Intermediate source sets shared by the JVM and Android targets only: analyse them as JVM against the
                // JVM target's compile classpath, so JVM-only declarations (@JvmStatic, java.*) and dependencies
                // resolve instead of being reported as unknown.
                if (name in JVM_SHARED_SOURCE_SETS) {
                    analysisPlatform.set(KotlinPlatform.JVM)
                    classpath.from(configurations.named(JVM_COMPILE_CLASSPATH))
                }
                // The Apple platform libraries and the engines' cinterop bindings exist only on macOS: elsewhere Dokka
                // cannot resolve Apple source sets (every Apple type is reported unresolved and the pages are broken),
                // so they are left out. Releases build the published API reference on macOS (release.yml).
                if (!isMacHost && APPLE_SOURCE_SET_PREFIXES.any(name::startsWith)) suppress.set(true)
                sourceLink {
                    localDirectory.set(rootDir)
                    remoteUrl("$pomUrl/blob/$sourceRef")
                    remoteLineSuffix.set("#L")
                }
            }
            // Kggml branding, as in the root build's aggregated site: logo, accent colour, favicons, link previews,
            // footer and a header link to the repository.
            pluginsConfiguration.withType<DokkaHtmlPluginParameters>().configureEach {
                customAssets.from(brandingAssets)
                customStyleSheets.from(brandingStylesheet)
                templatesDir.set(brandingTemplates)
                homepageLink.set(pomUrl)
                footerMessage.set(footer)
            }
        }
        if (providers.gradleProperty(DOKKA_VERIFY_PROPERTY).map(String::toBoolean).getOrElse(false)) {
            tasks.withType<DokkaGenerateTask>().configureEach {
                outputs.upToDateWhen { false }
                outputs.doNotCacheIf("-P$DOKKA_VERIFY_PROPERTY=true needs every Dokka warning in the log") { true }
            }
        }
    }

    public companion object {
        /** Name of the build-local repository used by the BOM consumer-resolution check and `:docs-snippets`. */
        public const val VERIFICATION_REPOSITORY_NAME: String = "kggmlVerification"

        /** Name of the build-local repository that `scripts/ci/stage-release.sh` bundles for Maven Central. */
        public const val STAGING_REPOSITORY_NAME: String = "kggmlStaging"

        /**
         * Name of the Central Portal snapshot repository registered with `-Pkggml.publishSnapshots=true`; its
         * credentials are the Gradle properties `kggmlSnapshotsUsername` and `kggmlSnapshotsPassword`.
         */
        public const val SNAPSHOTS_REPOSITORY_NAME: String = "kggmlSnapshots"

        /** Gradle property (`-Pkggml.publishSnapshots=true`) that registers the [SNAPSHOTS_REPOSITORY_NAME] repository. */
        public const val PUBLISH_SNAPSHOTS_PROPERTY: String = "kggml.publishSnapshots"

        /** Gradle property overriding the snapshot repository URL (default [CENTRAL_SNAPSHOTS_URL]). */
        public const val SNAPSHOTS_URL_PROPERTY: String = "kggml.snapshotsUrl"

        /** The Maven Central Publisher Portal snapshot repository (snapshots enabled for the `com.donfuldauer` namespace). */
        public const val CENTRAL_SNAPSHOTS_URL: String = "https://central.sonatype.com/repository/maven-snapshots/"

        /** Version suffix of a nightly snapshot. */
        public const val SNAPSHOT_SUFFIX: String = "-SNAPSHOT"

        /** Task writing the README that every (KDoc pointer) javadoc jar contains. */
        public const val JAVADOC_README_TASK: String = "kggmlJavadocReadme"

        /** Id of the Dokka 2.x Gradle plugin that renders the API reference of every library module. */
        public const val DOKKA_PLUGIN_ID: String = "org.jetbrains.dokka"

        /** Dokka task writing a module's standalone HTML site, packaged into its javadoc jars. */
        public const val DOKKA_HTML_TASK: String = "dokkaGeneratePublicationHtml"

        /** Opt-in marker of Kggml plumbing; Dokka leaves declarations carrying it out of the API reference. */
        public const val INTERNAL_API_ANNOTATION: String = "com.donfuldauer.kggml.core.InternalKggmlApi"

        /**
         * Logo files copied into every Dokka site's `images/`: the header logo for Dokka's light and dark themes, and
         * the favicon, whose name replaces Dokka's own `logo-icon.svg`.
         */
        public val DOKKA_BRANDING_ASSETS: List<String> = listOf(
            "docs/assets/logo/kggml-icon-light.svg",
            "docs/assets/logo/kggml-icon-dark.svg",
            "docs/api/images/logo-icon.svg",
            "docs/api/images/favicon-32.png",
            "docs/api/images/apple-touch-icon.png",
            "docs/api/images/kggml-social.png",
        )

        /**
         * Stylesheet replacing Dokka's `logo-styles.css` (same name): the header logo for each theme and the accent
         * colour.
         */
        public const val DOKKA_BRANDING_STYLESHEET: String = "docs/api/styles/logo-styles.css"

        /** Dokka templates overriding the defaults: `includes/page_metadata.ftl` (favicons, link-preview tags). */
        public const val DOKKA_BRANDING_TEMPLATES: String = "docs/api/templates"

        /** HTML footer message of every API reference page. */
        public const val DOKKA_BRANDING_FOOTER: String = "docs/api/footer.html"

        /** Gradle property (`-Pkggml.dokkaVerify=true`) that re-runs every Dokka task so its warnings are logged. */
        public const val DOKKA_VERIFY_PROPERTY: String = "kggml.dokkaVerify"

        /** Intermediate source sets shared by the JVM and Android targets only (analysed by Dokka as JVM). */
        private val JVM_SHARED_SOURCE_SETS: Set<String> = setOf("jniMain", "jvmCommonMain")

        /** Compile classpath of the `jvm()` target, used to analyse [JVM_SHARED_SOURCE_SETS]. */
        private const val JVM_COMPILE_CLASSPATH: String = "jvmCompileClasspath"

        /** Name prefixes of Apple-only source sets (Dokka analyses them only on a macOS host). */
        private val APPLE_SOURCE_SET_PREFIXES: List<String> = listOf("apple", "ios", "macos")

        /** Gradle property (`-Pkggml.release=true`) that makes signing mandatory. */
        public const val RELEASE_PROPERTY: String = "kggml.release"
    }
}
