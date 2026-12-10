// Fixture of ExperimentalApiTest (rule 5), parsed by Konsist and never compiled.
package com.donfuldauer.kggml.architecture.fixtures.signatures

/** An experimental class. */
@ExperimentalKggmlApi
public sealed class Image {
    /** Experimental through its enclosing class; its own signatures are fine. */
    public class Encoded(public val bytes: ByteArray) : Image()
}

/** A stable class whose name starts with an experimental one. */
public class ImageSet

/** Fine: names no experimental class ([ImageSet] is another word). */
public fun stable(images: ImageSet): Unit = Unit

/** Fine: experimental itself. */
@ExperimentalKggmlApi
public fun marked(images: List<Image>): Unit = Unit

/** Violation: parameter. */
public fun unmarkedParameter(images: List<Image>): Unit = Unit

/** Violation: receiver (a nested experimental class). */
public fun Encoded.unmarkedReceiver(): Int = 0

/** Violation: return type. */
public fun unmarkedReturn(): Image? = null

/** Fine: not public. */
internal fun internalUse(image: Image): Unit = Unit

/** Violations: the public constructor and the public property. */
public class Options(
    public val count: Int = 0,
    public val image: Image? = null,
)

/** Fine: an internal constructor, an annotated constructor property and a private property. */
public class Engine internal constructor(
    @property:ExperimentalKggmlApi
    public val image: Image,
) {
    private val cache: Image? = null

    /** Violation: a public property. */
    public val last: Image.Encoded?
        get() = null
}

/** Fine: an internal class. */
internal class Hidden(public val image: Image)
