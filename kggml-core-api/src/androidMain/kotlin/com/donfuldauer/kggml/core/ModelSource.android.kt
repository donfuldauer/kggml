package com.donfuldauer.kggml.core

import android.content.res.AssetFileDescriptor
import android.os.ParcelFileDescriptor

/**
 * The part of the file this descriptor covers, as a [ModelSource]: a model shipped as an asset
 * (`assets.openFd("model.gguf")`) or opened from a content URI (`contentResolver.openAssetFileDescriptor(uri, "r")`).
 *
 * An asset must be stored uncompressed (`androidResources { noCompress += "gguf" }`), or `openFd` fails. Keep this
 * descriptor open until the engine factory has returned, then close it ([ModelSource.FileDescriptor]).
 *
 * Experimental (#418).
 *
 * @throws IllegalArgumentException if the asset is empty.
 * @throws IllegalStateException if this descriptor is closed.
 */
@ExperimentalKggmlApi
public fun AssetFileDescriptor.toModelSource(): ModelSource.FileDescriptor = ModelSource.FileDescriptor(
    fd = parcelFileDescriptor.fd,
    offset = startOffset,
    length = if (declaredLength == AssetFileDescriptor.UNKNOWN_LENGTH) ModelSource.FileDescriptor.TO_END else declaredLength,
)

/**
 * The whole file behind this descriptor, as a [ModelSource]: a document of the Storage Access Framework
 * (`contentResolver.openFileDescriptor(uri, "r")`).
 *
 * Keep this descriptor open until the engine factory has returned, then close it ([ModelSource.FileDescriptor]). A
 * provider that streams its documents (some cloud storage) returns a pipe, which cannot be loaded: copy such a model to a
 * file first.
 *
 * Experimental (#418).
 *
 * @throws IllegalStateException if this descriptor is closed.
 */
@ExperimentalKggmlApi
public fun ParcelFileDescriptor.toModelSource(): ModelSource.FileDescriptor = ModelSource.FileDescriptor(fd)
