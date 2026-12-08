// Fixture of ExperimentalApiTest (rule 3), parsed by Konsist and never compiled.
package com.donfuldauer.kggml.architecture.fixtures.overrides

/** A supertype with experimental members. */
public interface Engine {
    /** Experimental. */
    @ExperimentalKggmlApi
    public val reason: String?

    /** Experimental. */
    @ExperimentalKggmlApi
    public fun snapshot(): ByteArray

    /** Stable. */
    public val name: String
}

/** An indirect supertype that overrides only stable members. */
public abstract class BaseEngine : Engine {
    override val name: String = "base"
}

/** Fine: the overrides keep the marker. */
public class MarkedEngine : BaseEngine() {
    @ExperimentalKggmlApi
    override val reason: String? = null

    @ExperimentalKggmlApi
    override fun snapshot(): ByteArray = ByteArray(0)
}

/** Fine: the class carries the marker. */
@ExperimentalKggmlApi
public class ExperimentalEngine : Engine {
    override val reason: String? = null
    override val name: String = "experimental"

    override fun snapshot(): ByteArray = ByteArray(0)
}

/** Violations: both overrides (through [BaseEngine]) drop the marker. */
public class UnmarkedEngine(override val reason: String?) : BaseEngine() {
    override fun snapshot(): ByteArray = ByteArray(0)
}

/** An experimental supertype: every member is experimental through the class. */
@ExperimentalKggmlApi
public interface Session {
    /** Experimental through [Session]. */
    public fun save(): ByteArray
}

/** Fine: the override keeps the marker. */
public class MarkedSession : Session {
    @ExperimentalKggmlApi
    override fun save(): ByteArray = ByteArray(0)
}

/** Violation: the override of a member of an experimental interface drops the marker. */
public class UnmarkedSession : Session {
    override fun save(): ByteArray = ByteArray(0)
}
