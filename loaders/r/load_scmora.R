# scMORA R loaders
#
# The local loader reads an unpacked library with
#   rna/{data,indices,indptr,shape}.npy
#   atac/{data,indices,indptr,shape}.npy
#   cells.parquet
#
# SciPy NPZ files, Hugging Face paths and H5MU files are delegated to the
# repository Python loaders through reticulate. No server path or token is used.

.parse_keep_mask <- function(x, field = "keep_if_excluding_doublets") {
  if (is.logical(x)) {
    out <- x
  } else if (is.numeric(x)) {
    if (any(!is.na(x) & !(x %in% c(0, 1)))) {
      stop("Unexpected numeric value in ", field)
    }
    out <- !is.na(x) & x == 1
    out[is.na(x)] <- TRUE
  } else {
    text <- tolower(trimws(as.character(x)))
    true_values <- text %in% c("1", "true", "t", "yes", "y", "on", "keep", "retain")
    false_values <- text %in% c("0", "false", "f", "no", "n", "off", "drop", "exclude")
    missing <- is.na(x) | is.na(text) | text == ""
    unknown <- !(true_values | false_values | missing)
    if (any(unknown)) {
      stop("Unexpected value in ", field, ": ", paste(unique(text[unknown]), collapse = ", "))
    }
    out <- true_values
    out[missing] <- TRUE
  }
  out[is.na(out)] <- TRUE
  out
}

.validate_cell_axis <- function(cells, n_rows, expected_cell_ids = NULL) {
  if (nrow(cells) != n_rows) {
    stop("cells metadata and matrix row counts do not match")
  }
  id_candidates <- c("cell_id", "cell_ids", "barcode", "barcodes", "obs_names", "cell")
  id_column <- id_candidates[id_candidates %in% names(cells)][1]
  if (length(id_column) && !is.na(id_column)) {
    ids <- as.character(cells[[id_column]])
    if (anyDuplicated(ids)) stop("Cell IDs are not unique in ", id_column)
    if (!is.null(expected_cell_ids) && !identical(ids, as.character(expected_cell_ids))) {
      stop("Cell IDs do not match the metadata row order")
    }
  } else if (!is.null(expected_cell_ids)) {
    stop("Expected cell IDs were supplied but cells metadata has no cell-ID column")
  }
  invisible(TRUE)
}

.parse_predicted_mask <- function(x, field = "predicted_doublet") {
  out <- rep(TRUE, length(x))
  for (i in seq_along(x)) {
    value <- x[[i]]
    if (is.na(value)) next
    if (is.numeric(value)) {
      if (!(value %in% c(-1, 0, 1))) stop("Unexpected numeric value in ", field)
      out[[i]] <- value != 1
    } else {
      text <- tolower(trimws(as.character(value)))
      if (text %in% c("", "-1", "unassessed", "unknown", "na", "nan")) next
      if (text %in% c("1", "true", "t", "yes", "y", "on", "keep", "retain")) out[[i]] <- FALSE
      else if (text %in% c("0", "false", "f", "no", "n", "off", "drop", "exclude")) out[[i]] <- TRUE
      else stop("Unexpected value in ", field, ": ", text)
    }
  }
  out
}

load_csr_arrays <- function(directory) {
  if (!requireNamespace("RcppCNPy", quietly = TRUE)) {
    stop("Install RcppCNPy to read CSR .npy arrays")
  }
  if (!requireNamespace("Matrix", quietly = TRUE)) {
    stop("Install Matrix to build sparse matrices")
  }
  directory <- normalizePath(directory, mustWork = TRUE)
  files <- file.path(directory, c("data.npy", "indices.npy", "indptr.npy", "shape.npy"))
  if (!all(file.exists(files))) {
    stop("CSR directory must contain data.npy, indices.npy, indptr.npy and shape.npy")
  }
  data <- RcppCNPy::npyLoad(files[1])
  indices <- as.integer(RcppCNPy::npyLoad(files[2]))
  indptr <- as.integer(RcppCNPy::npyLoad(files[3]))
  shape <- as.integer(RcppCNPy::npyLoad(files[4]))
  if (length(shape) != 2L || any(shape < 0L)) {
    stop("shape.npy must contain two non-negative dimensions")
  }
  if (length(indptr) != shape[1L] + 1L || length(indices) != length(data)) {
    stop("CSR arrays have inconsistent lengths")
  }
  if (length(indptr) && (indptr[1L] != 0L || indptr[length(indptr)] != length(data) || any(diff(indptr) < 0))) {
    stop("Invalid CSR indptr")
  }
  if (length(indices) && (min(indices) < 0L || max(indices) >= shape[2L])) {
    stop("CSR column indices are outside shape")
  }
  if (!length(data)) {
    return(Matrix::sparseMatrix(dims = shape, repr = "C"))
  }
  row <- rep(seq_len(shape[1L]), diff(indptr))
  Matrix::sparseMatrix(i = row, j = indices + 1L, x = as.numeric(data), dims = shape, repr = "C")
}

.read_metadata_npz <- function(path, n_rows, cells) {
  if (!requireNamespace("reticulate", quietly = TRUE)) {
    stop("Install reticulate to read a metadata NPZ sidecar")
  }
  numpy <- reticulate::import("numpy", delay_load = FALSE)
  z <- numpy$load(path, allow_pickle = FALSE)
  on.exit(z$close(), add = TRUE)
  keys <- as.character(reticulate::py_to_r(z$files))
  arrays <- setNames(lapply(keys, function(key) {
    as.vector(reticulate::py_to_r(z[[key]]))
  }), keys)
  for (key in intersect(c("keep_if_excluding_doublets", "predicted_doublet", "cell_id", "row_index"), names(arrays))) {
    arrays[[key]] <- as.vector(arrays[[key]])
  }
  if ("row_index" %in% names(arrays)) {
    row_index <- as.integer(arrays$row_index)
    if (length(row_index) != n_rows || !identical(row_index, seq_len(n_rows) - 1L)) {
      stop("Doublet metadata row_index does not match the matrix row order")
    }
  }
  if ("cell_id" %in% names(arrays)) {
    ids <- as.character(arrays$cell_id)
    id_candidates <- c("cell_id", "cell_ids", "barcode", "barcodes", "obs_names", "cell")
    id_column <- id_candidates[id_candidates %in% names(cells)][1]
    if (!length(id_column) || is.na(id_column)) stop("Doublet metadata has cell_id but cells metadata has no cell-ID column")
    if (length(ids) != n_rows || !identical(ids, as.character(cells[[id_column]]))) {
      stop("Doublet metadata cell_id order does not match the cells table")
    }
  }
  mask <- NULL
  if ("keep_if_excluding_doublets" %in% names(arrays)) {
    mask <- .parse_keep_mask(arrays$keep_if_excluding_doublets)
  } else if ("predicted_doublet" %in% names(arrays)) {
    predicted <- arrays$predicted_doublet
    if (is.numeric(predicted)) {
      if (any(!is.na(predicted) & !(predicted %in% c(-1, 0, 1)))) stop("predicted_doublet must use -1, 0 and 1 codes")
      mask <- predicted != 1
    } else {
      mask <- !.parse_keep_mask(predicted, field = "predicted_doublet")
    }
  }
  if (!is.null(mask) && length(mask) != n_rows) stop("Doublet metadata mask has a different row count")
  list(mask = mask, arrays = arrays)
}

load_scmora_npz <- function(data_dir, filter_doublets = FALSE, expected_cell_ids = NULL, metadata_file = NULL) {
  if (!requireNamespace("arrow", quietly = TRUE)) {
    stop("Install arrow to read cells.parquet")
  }
  data_dir <- normalizePath(data_dir, mustWork = TRUE)
  if (!is.null(metadata_file) && (!length(metadata_file) || is.na(metadata_file) || !nzchar(metadata_file))) {
    metadata_file <- NULL
  }
  cells <- as.data.frame(arrow::read_parquet(file.path(data_dir, "cells.parquet")))
  rna <- load_csr_arrays(file.path(data_dir, "rna"))
  atac <- load_csr_arrays(file.path(data_dir, "atac"))
  .validate_cell_axis(cells, nrow(rna), expected_cell_ids)
  if (nrow(atac) != nrow(rna)) {
    stop("RNA and ATAC matrices must share the same cell row count")
  }
  metadata <- NULL
  sidecar_mask <- NULL
  if (!is.null(metadata_file)) {
    metadata <- .read_metadata_npz(metadata_file, nrow(cells), cells)
    sidecar_mask <- metadata$mask
  }
  if (!is.null(sidecar_mask) && "keep_if_excluding_doublets" %in% names(cells)) {
    table_mask <- .parse_keep_mask(cells[["keep_if_excluding_doublets"]])
    if (!identical(table_mask, sidecar_mask)) stop("cells metadata and doublet metadata use different keep masks")
  }
  filtered <- FALSE
  if (isTRUE(filter_doublets)) {
    field <- "keep_if_excluding_doublets"
    if (field %in% names(cells)) {
      keep <- .parse_keep_mask(cells[[field]], field)
    } else if (!is.null(sidecar_mask)) {
      keep <- sidecar_mask
    } else {
      warning(field, " is absent. No doublet filtering was applied.")
      keep <- NULL
    }
    if (!is.null(keep)) {
      rna <- rna[keep, , drop = FALSE]
      atac <- atac[keep, , drop = FALSE]
      cells <- cells[keep, , drop = FALSE]
      rownames(cells) <- NULL
      filtered <- TRUE
    }
  }
  result <- list(rna = rna, atac = atac, cells = cells, doublet_filter_applied = filtered)
  if (!is.null(metadata)) result$metadata <- metadata$arrays
  result
}

.resolve_python_loader <- function(python_module = NULL) {
  candidates <- character()
  if (!is.null(python_module)) candidates <- c(candidates, python_module)
  candidates <- c(
    candidates,
    file.path(getwd(), "loaders", "python", "load_hf_npz.py"),
    file.path(getwd(), "..", "python", "load_hf_npz.py")
  )
  for (frame in sys.frames()) {
    source_file <- frame$ofile
    if (!is.null(source_file)) {
      candidates <- c(candidates, file.path(dirname(source_file), "..", "python", "load_hf_npz.py"))
    }
  }
  candidates <- unique(candidates[!is.na(candidates) & nzchar(candidates)])
  for (candidate in candidates) {
    if (file.exists(candidate) && !dir.exists(candidate)) return(normalizePath(candidate))
  }
  stop("Cannot find loaders/python/load_hf_npz.py. Supply python_module explicitly.")
}

.py_csr_to_dgC <- function(x) {
  if (!requireNamespace("reticulate", quietly = TRUE)) {
    stop("Install reticulate to convert SciPy CSR matrices")
  }
  if (!requireNamespace("Matrix", quietly = TRUE)) {
    stop("Install Matrix to build sparse matrices")
  }
  data <- as.numeric(reticulate::py_to_r(x$data))
  indices <- as.integer(reticulate::py_to_r(x$indices))
  indptr <- as.integer(reticulate::py_to_r(x$indptr))
  shape <- as.integer(reticulate::py_to_r(x$shape))
  if (length(shape) != 2L || length(indptr) != shape[1L] + 1L) {
    stop("Python matrix has an invalid CSR shape")
  }
  if (!length(data)) return(Matrix::sparseMatrix(dims = shape, repr = "C"))
  row <- rep(seq_len(shape[1L]), diff(indptr))
  Matrix::sparseMatrix(i = row, j = indices + 1L, x = data, dims = shape, repr = "C")
}

load_scmora_hf <- function(data_dir = NULL, repo_id = NULL, rna_file = NULL, atac_file = NULL,
                           cells_file = NULL, manifest_file = NULL, library_accession = NULL,
                           revision = NULL, filter_doublets = FALSE, python = NULL,
                           python_module = NULL, metadata_file = NULL) {
  if (!requireNamespace("reticulate", quietly = TRUE)) {
    stop("Install reticulate to use the Python NPZ loader")
  }
  if (!is.null(python)) reticulate::use_python(python, required = TRUE)
  if (is.null(data_dir) && is.null(repo_id)) stop("Provide data_dir or repo_id")
  module_path <- .resolve_python_loader(python_module)
  module <- reticulate::import_from_path("load_hf_npz", path = dirname(module_path), delay_load = FALSE)
  if (!is.null(library_accession) || !is.null(manifest_file)) {
    if (is.null(library_accession) || is.null(manifest_file)) {
      stop("library_accession and manifest_file are required together")
    }
    py_bundle <- module$load_library_from_manifest(
      library_accession,
      manifest_file = manifest_file,
      repo_id = repo_id,
      revision = revision,
      local_dir = data_dir,
      metadata_file = metadata_file,
      keep_if_excluding_doublets = filter_doublets
    )
  } else {
    py_bundle <- module$load_library(
      repo_id = repo_id,
      rna_file = rna_file,
      atac_file = atac_file,
      cells_file = cells_file,
      revision = revision,
      local_dir = data_dir,
      metadata_file = metadata_file,
      keep_if_excluding_doublets = filter_doublets
    )
  }
  cells <- as.data.frame(reticulate::py_to_r(py_bundle$cells))
  list(
    rna = .py_csr_to_dgC(py_bundle$rna),
    atac = .py_csr_to_dgC(py_bundle$atac),
    cells = cells,
    doublet_filter_applied = isTRUE(reticulate::py_to_r(py_bundle$doublet_filter_applied))
  )
}

load_scmora_h5mu <- function(path, filter_doublets = FALSE, python = NULL, python_module = NULL) {
  if (!requireNamespace("reticulate", quietly = TRUE)) stop("Install reticulate to use muon")
  if (!is.null(python)) reticulate::use_python(python, required = TRUE)
  module_path <- file.path(dirname(.resolve_python_loader(python_module)), "load_h5mu.py")
  if (!file.exists(module_path)) stop("Cannot find loaders/python/load_h5mu.py")
  module <- reticulate::import_from_path("load_h5mu", path = dirname(module_path), delay_load = FALSE)
  module$load_h5mu(path, keep_if_excluding_doublets = filter_doublets)
}

query_scmora_api <- function(route = "/api/summary", base_url = Sys.getenv("SCMORA_API_BASE", "https://www.scmora.cn"), query = list()) {
  if (!requireNamespace("jsonlite", quietly = TRUE)) stop("Install jsonlite to query the API")
  url <- paste0(sub("/$", "", base_url), ifelse(startsWith(route, "/"), route, paste0("/", route)))
  if (length(query)) {
    encoded <- vapply(names(query), function(k) paste0(utils::URLencode(k), "=", utils::URLencode(as.character(query[[k]]))), character(1))
    url <- paste0(url, "?", paste(encoded, collapse = "&"))
  }
  jsonlite::fromJSON(url, simplifyVector = FALSE)
}

as_seurat <- function(bundle, rna_features = NULL, atac_features = NULL, add_atac = FALSE) {
  if (!requireNamespace("SeuratObject", quietly = TRUE)) stop("Install SeuratObject to create a Seurat object")
  if (!requireNamespace("Matrix", quietly = TRUE)) stop("Install Matrix to create a Seurat object")
  cells <- as.data.frame(bundle$cells)
  id_candidates <- c("cell_id", "cell_ids", "barcode", "barcodes", "obs_names", "cell")
  id_column <- id_candidates[id_candidates %in% names(cells)][1]
  cell_ids <- if (length(id_column) && !is.na(id_column)) as.character(cells[[id_column]]) else as.character(seq_len(nrow(cells)))
  cell_ids <- make.unique(cell_ids)
  rownames(cells) <- cell_ids
  rna_counts <- Matrix::t(bundle$rna)
  if (!is.null(rna_features)) {
    if (length(rna_features) != nrow(rna_counts)) stop("rna_features does not match RNA columns")
    rownames(rna_counts) <- make.unique(as.character(rna_features))
  }
  colnames(rna_counts) <- cell_ids
  object <- SeuratObject::CreateSeuratObject(counts = rna_counts, meta.data = cells)
  if (isTRUE(add_atac)) {
    if (!requireNamespace("Signac", quietly = TRUE)) stop("Install Signac to add the ATAC assay")
    if (!requireNamespace("GenomicRanges", quietly = TRUE) || !requireNamespace("IRanges", quietly = TRUE)) {
      stop("Install GenomicRanges and IRanges to add the ATAC assay")
    }
    if (is.null(atac_features)) stop("atac_features is required for a Signac assay")
    required <- c("chrom", "start", "end")
    if (!all(required %in% names(atac_features))) stop("ATAC features need chrom, start and end columns")
    atac_counts <- Matrix::t(bundle$atac)
    if (nrow(atac_counts) != nrow(atac_features)) stop("atac_features does not match ATAC columns")
    feature_ids <- if ("feature_id" %in% names(atac_features)) as.character(atac_features$feature_id) else seq_len(nrow(atac_features))
    rownames(atac_counts) <- make.unique(feature_ids)
    colnames(atac_counts) <- cell_ids
    ranges <- GenomicRanges::GRanges(
      seqnames = as.character(atac_features$chrom),
      ranges = IRanges::IRanges(start = as.integer(atac_features$start) + 1L, end = as.integer(atac_features$end))
    )
    object[["ATAC"]] <- Signac::CreateChromatinAssay(counts = atac_counts, ranges = ranges)
  }
  object
}

load_scmora_seurat <- function(data_dir, rna_feature_names, atac_feature_names, filter_doublets = TRUE, genome = NULL) {
  if (!requireNamespace("SeuratObject", quietly = TRUE)) stop("Install SeuratObject to create a Seurat object")
  if (!requireNamespace("Signac", quietly = TRUE)) stop("Install Signac to add the ATAC assay")
  bundle <- load_scmora_npz(data_dir, filter_doublets = filter_doublets)
  if (length(rna_feature_names) != ncol(bundle$rna) || length(atac_feature_names) != ncol(bundle$atac)) {
    stop("feature-name vectors do not match matrix columns")
  }
  ids <- if ("cell_id" %in% names(bundle$cells)) as.character(bundle$cells$cell_id) else as.character(seq_len(nrow(bundle$cells)))
  ids <- make.unique(ids)
  rownames(bundle$cells) <- ids
  rna_counts <- Matrix::t(bundle$rna)
  atac_counts <- Matrix::t(bundle$atac)
  rownames(rna_counts) <- make.unique(as.character(rna_feature_names))
  rownames(atac_counts) <- make.unique(as.character(atac_feature_names))
  colnames(rna_counts) <- ids
  colnames(atac_counts) <- ids
  obj <- SeuratObject::CreateSeuratObject(counts = rna_counts, meta.data = bundle$cells, assay = "RNA")
  obj[["ATAC"]] <- Signac::CreateChromatinAssay(counts = atac_counts, genome = genome)
  obj
}

# Five-line local example:
# source("loaders/r/load_scmora.R")
# bundle <- load_scmora_npz(Sys.getenv("SCMORA_LIBRARY_DIR"), filter_doublets = TRUE, metadata_file = Sys.getenv("SCMORA_METADATA"))
# obj <- as_seurat(bundle, rna_features = read.csv(Sys.getenv("SCMORA_RNA_FEATURES"), sep = "\t")$feature_id)
# summary(obj)
# summary <- query_scmora_api("/api/summary")
