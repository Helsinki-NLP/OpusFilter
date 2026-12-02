"""Processor for filter configurations"""

import collections
import copy
import functools
import itertools
import logging
import math
import multiprocessing
import operator
import os
import pickle
import random
import sys
import tempfile
from itertools import chain

import json
from tqdm import tqdm

from . import ConfigurationError, OpusFilterRuntimeError
from . import embeddings
from . import lm
from . import pipeline
from . import subwords
from . import segment_hash
from . import tokenization
from . import word_alignment
from .util import file_open, text_file_open, file_download, Var, VarStr, count_lines, strip_compression_suffix
from .validate import validate_configuration


logger = logging.getLogger(__name__)


def dict_get(key, dictionary):
    """Recursive get for multi-part key with dot (.) as separator

    Example:
    dict_get("foo.bar", {"foo": {"bar": 5}}) -> 5

    Raises KeyError for missing keys.

    """
    parts = key.split('.')
    first = parts.pop(0)
    if isinstance(dictionary, list):
        value = dictionary[int(first)]
    else:
        value = dictionary[first]
    return value if not parts else dict_get('.'.join(parts), value)


def dict_set(key, value, dictionary):
    """Recursive set for multi-part key with dot (.) as separator

    Example:
    dict_set("foo.x", 1, {"foo": {"bar": 5}}) -> {"foo": {"bar": 5, "x": 1}}

    Creates new sub-dictionaries if needed. However, if a key exists
    with a non-dictionary value, TypeError is raised.

    """
    parts = key.split('.')
    while parts:
        first = parts.pop(0)
        if not parts:
            dictionary[first] = value
            return
        if first not in dictionary:
            dictionary[first] = {}
        dictionary = dictionary[first]


def _run_parallel_task(func_name, obj, parameters, overwrite):
    """Global helper function for ParallelWrapper"""
    func = getattr(obj, func_name)
    if hasattr(func, "__wrapped__"):
        func = func.__wrapped__
    func(obj, parameters, overwrite)


class ParallelWrapper:
    """Decorator for parallelizing OpusFilter steps

    This decorator will split "inputs" and "outputs" (or "output")
    into shareds and process them in parallel. Finally, all the
    intermediate result will be merged into a single file. All the
    intermediate files will be deleted.

    """

    def __init__(self, extra_parameters, extra_outputs=None):
        if "inputs" not in extra_parameters:
            raise ConfigurationError("'inputs' is required in extra_parameters to parallelize.")
        if "outputs" not in extra_parameters and "output" not in extra_parameters:
            raise ConfigurationError("'outputs' or 'output' is required in extra_parameters to parallelize.")
        self.extra_parameters = extra_parameters
        self.extra_outputs = list(extra_outputs or [])
        self.func = None

    def __call__(self, func):
        self.func = func

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            return self.parallelize(*args, **kwargs)
        return wrapper

    @staticmethod
    def split(infiles, outfiles, n_jobs):
        """split files into parts, and write them to temporary files"""
        chunk_size = int(math.ceil(count_lines(infiles[0]) / n_jobs))
        in_chunked_files = []
        out_chunked_files = []
        infileobjs = [text_file_open(infile) for infile in infiles]
        for i, lines in enumerate(zip(*infileobjs)):
            if i % chunk_size == 0:
                intmpfiles = [tempfile.mkstemp(dir=os.path.dirname(infile),
                              suffix=f".part{str(i // chunk_size)}.{os.path.basename(infile)}")[1] for infile in infiles]
                in_chunked_files.append(intmpfiles)
                intmpfiles_objs = [text_file_open(intmpfile, mode="w") for intmpfile in intmpfiles]
                outtmpfiles = [tempfile.mktemp(dir=os.path.dirname(outfile),
                               suffix=f".part{str(i // chunk_size)}.{os.path.basename(outfile)}") for outfile in outfiles]
                out_chunked_files.append(outtmpfiles)

            for line, tmpfile in zip(lines, intmpfiles_objs):
                tmpfile.write(line)
        return in_chunked_files, out_chunked_files

    @staticmethod
    def merge(in_chunked_files, outfiles, out_chunked_files, limit):
        """merge temporary files into final files and delete temporary files"""
        for outfile, parts in zip(outfiles, zip(*out_chunked_files)):
            with file_open(outfile, 'w') as out:
                finput = chain.from_iterable(file_open(part) for part in parts)
                for i, line in enumerate(finput):
                    out.write(line)
                    if limit and i >= limit - 1:
                        break
            for part in parts:
                os.unlink(part)
        for parts in in_chunked_files:
            for part in parts:
                os.unlink(part)

    def parallelize(self, obj, parameters, overwrite=False):
        """Wrapper for parallelizing a function"""
        # check if parameters are valid
        n_jobs = parameters.pop('n_jobs', obj.default_n_jobs)
        if n_jobs <= 1:
            self.func(obj, parameters, overwrite)
            return
        # pylint: disable=W0212
        obj._check_extra_parameters(self.extra_parameters, parameters)
        infiles = [os.path.join(obj.output_dir, fname) for fname in parameters['inputs']]
        if "outputs" in parameters:
            outfiles = [os.path.join(obj.output_dir, fname) for fname in parameters['outputs']]
        elif "output" in parameters:  # function `score` use `output` instead of `outputs`
            outfiles = [os.path.join(obj.output_dir, parameters['output'])]
        extra_outfiles = [
            os.path.join(obj.output_dir, parameters[name])
            for name in self.extra_outputs if parameters.get(name)
        ]
        all_outfiles = outfiles + extra_outfiles
        if len(outfiles) != len(infiles) and "outputs" in parameters:
            raise ConfigurationError("Number of input and output files should match in sort")
        if not overwrite and all(os.path.isfile(outfile) for outfile in all_outfiles):
            logger.info("Output files exists, skipping step")
            return
        in_chunked_files, out_chunked_files = self.split(infiles, all_outfiles, n_jobs)
        # run jobs in parallel
        sub_processes = []
        # Python>=3.14 restricts passing internal functions in multiprocessing, so pass its name instead
        func_name = self.func.__name__
        for intmpfiles, outtmpfiles in zip(in_chunked_files, out_chunked_files):
            parameters_i = copy.deepcopy(parameters)
            parameters_i["inputs"] = intmpfiles
            if "outputs" in parameters:
                parameters_i["outputs"] = [
                    os.path.relpath(path, obj.output_dir)
                    for path in outtmpfiles[:len(outfiles)]
                ]
            elif "output" in parameters:  # function `score` use `output` instead of `outputs`
                parameters_i["output"] = os.path.relpath(outtmpfiles[0], obj.output_dir)
            for name, outtmpfile in zip(self.extra_outputs, outtmpfiles[len(outfiles):]):
                parameters_i[name] = os.path.relpath(outtmpfile, obj.output_dir)
            process = multiprocessing.Process(
                target=_run_parallel_task,
                args=(func_name, obj, parameters_i, overwrite)
            )
            process.daemon = True
            process.start()
            sub_processes.append(process)
        for process in sub_processes:
            process.join()
        limit = parameters.get('limit', None)
        self.merge(in_chunked_files, all_outfiles, out_chunked_files, limit)


# pylint: disable=R0904
class OpusFilter:
    """Apply filters to language data"""

    def __init__(self, configuration):
        validate_configuration(configuration)
        self.configuration = configuration
        self.output_dir = configuration.get('common', {}).get('output_directory')
        if not self.output_dir:
            logger.warning('Output directory not specified. Writing files to current directory.')
            self.output_dir = '.'
        elif not os.path.isdir(self.output_dir):
            logger.warning('Directory "%s" does not exist. It will be created.', self.output_dir)
            os.mkdir(self.output_dir)
        self.constants = configuration.get('common', {}).get('constants', {})
        self.chunksize = configuration.get('common', {}).get('chunksize', 100000)
        self.default_n_jobs = configuration.get('common', {}).get('default_n_jobs', 1)
        self.step_functions = {
            'opus_read': self.read_from_opus,
            'hf_read': self.read_from_hf,
            'filter': self.filter_data,
            'concatenate': self.concatenate,
            'subset': self.get_subset,
            'train_bpe': self.train_bpe,
            'train_morfessor': self.train_morfessor,
            'train_ngram': self.train_ngram,
            'train_alignment': self.train_alignment,
            'train_nearest_neighbors': self.train_nearest_neighbors,
            'score': self.score_data,
            'train_classifier': self.train_classifier,
            'classify': self.classify,
            'join': self.join_scores,
            'sort': self.sort_files,
            'head': self.head,
            'tail': self.tail,
            'slice': self.slice,
            'product': self.product,
            'remove_duplicates': self.remove_duplicates,
            'split': self.split,
            'unzip': self.unzip,
            'preprocess': self.preprocess,
            'download': self.download_file,
            'write': self.write_to_file
        }

    def execute_steps(self, overwrite=False, last=None):
        """Execute steps in the same order as they are in the configuration"""
        for num, step in enumerate(self.configuration['steps']):
            if last is not None and num + 1 > last:
                logger.info('Stopping after step %s', last)
                break
            self._run_step(step, num + 1, overwrite)

    def execute_step(self, num, overwrite=False):
        """Execute single step in the configuration (first = 1, last = -1)

        Does not check any dependencies and may fail if the input
        files do not exist.

        """
        step = self.configuration['steps'][num if num < 0 else num - 1]
        self._run_step(step, num, overwrite)

    @staticmethod
    def _check_variables(variables):
        """Check that variable definitions are valid"""
        lengths = set()
        for key, value in variables.items():
            if not isinstance(value, list):
                raise ConfigurationError(f"Variable {key} does not define a list")
            lengths.add(len(value))
            if len(lengths) > 1:
                raise ConfigurationError(
                    f"Variable {key} has a different length of values than the previous")
        return list(lengths)[0] if lengths else 0

    def _expand_parameters(self, obj, namespace):
        """Expand Var and VarStr objects in obj"""
        if isinstance(obj, list):
            return [self._expand_parameters(x, namespace) for x in obj]
        if isinstance(obj, dict):
            return {self._expand_parameters(key, namespace): self._expand_parameters(value, namespace)
                    for key, value in obj.items()}
        if isinstance(obj, VarStr):
            try:
                formatted = obj.value.format(**namespace)
            except (KeyError, IndexError) as err:
                raise ConfigurationError(
                    f"String substitutions not defined in the context: {obj.value}") from err
            return formatted
        if isinstance(obj, Var):
            if obj.value not in namespace:
                raise ConfigurationError(f"Variable not defined in the context: {obj.value}")
            return namespace[obj.value]
        return obj

    def _run_step(self, step, num, overwrite):
        """Run given step"""
        logger.info('Running step %s: %s', num, step['type'])
        variables = step.get('variables', {})
        namespace = copy.copy(self.constants)
        namespace.update(step.get('constants', {}))
        if variables:
            num_choices = self._check_variables(variables)
            if not num_choices:
                logger.warning("Variable value lists are empty, skipping step")
            for idx in range(num_choices):
                for key, values in variables.items():
                    namespace[key] = values[idx]
                parameters = self._expand_parameters(step['parameters'], namespace)
                logger.info("- substep %s: %s", idx + 1, dict(namespace))
                logger.debug("  parameters: %s", parameters)
                self.step_functions[step['type']](parameters, overwrite=overwrite)
        else:
            parameters = self._expand_parameters(step['parameters'], namespace)
            logger.debug("  parameters: %s", parameters)
            self.step_functions[step['type']](parameters, overwrite=overwrite)

    @staticmethod
    def _check_extra_parameters(valid_keys, parameters):
        """Warn if parameters dict has keys outside valid_keys"""
        extra = []
        for key in parameters:
            if key not in valid_keys:
                logger.error("Unknown parameter '%s' with value: %s", key, parameters[key])
                extra.append(key)
        if extra:
            raise ConfigurationError(f"Unknown parameter keys: {', '.join(extra)}")

    def read_from_opus(self, parameters, overwrite=False):
        """Download and read a corpus from OPUS using OpusTools

        Sentence pairs can be preprocessed and filtered inline with
        optional ``preprocessors`` and ``filters`` parameters (same
        config format as the ``preprocess`` and ``filter`` steps,
        respectively). Preprocessors are applied before filters. When
        either is present, OpusTools' output is streamed, processed,
        and written to the final output — avoiding the need for
        separate ``preprocess`` or ``filter`` steps after reading.

        For details, see:
        * OPUS corpus collection :cite:`tiedemann-2016-parallel`.
        * OpusTools :cite:`aulamo-etal-2020-opustools`.

        """
        from opustools import OpusRead
        self._check_extra_parameters(
            {'src_output', 'tgt_output', 'suppress_prompts', 'release', 'corpus_name',
             'source_language', 'target_language', 'preprocessing', 'preprocessors',
             'filters', 'filterfalse', 'doc_level', 'limit', 'slice', 'score_output',
             'synthetic'}, parameters)
        src_out = os.path.join(self.output_dir, parameters['src_output'])
        tgt_out = os.path.join(self.output_dir, parameters['tgt_output'])
        dataslice = parameters.get('slice')
        filters = parameters.get('filters', [])
        preprocessors = parameters.get('preprocessors', [])
        score_out = self._get_score_output(parameters, self.output_dir, 'opus_read')
        synthetic = parameters.get('synthetic', False)
        preprocessing = parameters.get('preprocessing', 'raw')
        if synthetic and preprocessing not in ('xml', 'raw'):
            raise ConfigurationError(
                "synthetic opus_read supports only 'xml' and 'raw' preprocessing")
        if self._outputs_exist([src_out, tgt_out, score_out], overwrite):
            logger.info("Output files exists, skipping step")
            return
        if 'suppress_prompts' not in parameters:
            logger.warning("By default prompting to download corpus")
            logger.warning("To suppress prompts include `suppress_prompts: true`")
            parameters['suppress_prompts'] = False
        if 'release' not in parameters:
            logger.info("No release version provided for corpus %s, using 'latest'",
                        parameters['corpus_name'])
            parameters['release'] = 'latest'
        limit = parameters.get('limit')
        reader_kwargs = {
            'directory': parameters['corpus_name'],
            'source': parameters['source_language'],
            'target': parameters['target_language'],
            'release': parameters['release'],
            'suppress_prompts': parameters['suppress_prompts'],
            'preprocess': preprocessing,
            'maximum': limit if limit is not None else -1,
            # For printPairs: set write_mode based on the src suffix (expects tgt has the same)
            'write_mode': 'jsonl' if strip_compression_suffix(src_out).endswith('.jsonl') else 'moses',
            'write': None if (filters or preprocessors) else [src_out, tgt_out],
            'leave_non_alignments_out': True,
            'doc_level': parameters.get('doc_level', False),
            'download_dir': self.output_dir,
        }
        if synthetic:
            reader_kwargs['synthetic'] = True
        opus_reader = OpusRead(**reader_kwargs)
        try:
            if dataslice or filters or preprocessors:
                from .pipeline import PreprocessorPipeline
                pair_gen = self._slice_pairs(opus_reader.yieldPairs(), dataslice)
                if preprocessors:
                    preprocess_pipe = PreprocessorPipeline.from_config(
                        preprocessors, workdir=self.output_dir)
                    pair_gen = preprocess_pipe.process(pair_gen)
                if filters:
                    pair_gen = self._apply_filters(
                        pair_gen, filters, self.output_dir,
                        filterfalse=parameters.get('filterfalse', False),
                        with_scores=bool(score_out))
                self._write_pairs(pair_gen, [src_out, tgt_out],
                                  score_output=score_out, limit=limit)
            else:
                opus_reader.printPairs()
        except Exception as err:
            cleanup = [src_out, tgt_out]
            if score_out:
                cleanup.append(score_out)
            for outfile in cleanup:
                if os.path.isfile(outfile):
                    os.unlink(outfile)
            raise err

    def read_from_hf(self, parameters, overwrite=False):
        """Download and read a corpus from Hugging Face Datasets

        Reads sentence pairs from a Hugging Face dataset and writes
        source and target sentences to separate output files.

        Sentence pairs can be preprocessed and filtered inline with
        optional ``preprocessors`` and ``filters`` parameters (same
        config format as the ``preprocess`` and ``filter`` steps,
        respectively). Preprocessors are applied before filters.

        Two modes are supported:

        **Single-config mode** (default):
        Source and target within one config, accessed via:
        - Direct columns: ``src_field`` / ``tgt_field`` (default ``'src'`` / ``'tgt'``)
        - ``translation`` column: ``src_lang`` / ``tgt_lang`` extract texts
          from language-keyed dicts.

        **Cross-config mode** (for datasets like
        ``Helsinki-NLP/nemotron-cc-translated`` where each config holds one
        language and records are linked by an ID field):
        Use ``src_config`` and ``tgt_config`` to specify the two configs.
        ``id_field`` (required) names the column containing the record ID.
        Rows are matched by ID via a streaming merge-join (O(1) memory,
        assumes both configs are sorted by the ID field).

        """
        self._check_extra_parameters(
            {'dataset', 'config', 'src_config', 'tgt_config', 'id_field',
             'split', 'src_field', 'tgt_field', 'src_lang', 'tgt_lang',
             'src_output', 'tgt_output', 'limit', 'newline_replacement',
             'preprocessors', 'filters', 'filterfalse', 'slice',
             'score_output'},
            parameters)
        src_out = os.path.join(self.output_dir, parameters['src_output'])
        tgt_out = os.path.join(self.output_dir, parameters['tgt_output'])
        score_out = self._get_score_output(parameters, self.output_dir, 'hf_read')
        if self._outputs_exist([src_out, tgt_out, score_out], overwrite):
            logger.info("Output files exists, skipping step")
            return
        # Run in a subprocess to isolate datasets' background threads
        # which otherwise cause a GIL crash at shutdown.
        import multiprocessing as mp
        ctx = mp.get_context('spawn')
        proc = ctx.Process(
            target=OpusFilter._hf_read_worker,
            args=(parameters, self.output_dir))
        proc.start()
        proc.join()
        if proc.exitcode != 0:
            raise OpusFilterRuntimeError(
                f"hf_read subprocess failed with exit code {proc.exitcode}")

    @staticmethod
    def _hf_read_worker(parameters, output_dir):
        """Run hf_read in a subprocess (isolates datasets threads).

        After writing is complete, the process is terminated immediately
        via ``os._exit(0)`` to skip Python's module shutdown sequence,
        which would otherwise crash on C-level threads spawned by
        pyarrow / ``datasets``.
        """
        logging.basicConfig(level=logging.INFO)

        class _IterCount:
            """Counts items consumed from an iterator"""
            __slots__ = ('it', 'count')
            def __init__(self, it):
                self.it = iter(it)
                self.count = 0
            def __next__(self):
                item = next(self.it)
                self.count += 1
                return item
            def __iter__(self):
                return self

        src_field = parameters.get('src_field', 'src')
        tgt_field = parameters.get('tgt_field', 'tgt')
        src_lang = parameters.get('src_lang')
        tgt_lang = parameters.get('tgt_lang')
        limit = parameters.get('limit')
        split = parameters.get('split', 'train')
        newline_replacement = parameters.get('newline_replacement', ' ')
        src_out = os.path.join(output_dir, parameters['src_output'])
        tgt_out = os.path.join(output_dir, parameters['tgt_output'])
        score_out = OpusFilter._get_score_output(parameters, output_dir)
        if src_out.endswith('.jsonl') or tgt_out.endswith('.jsonl'):
            newline_replacement = None
        src_config = parameters.get('src_config')
        tgt_config = parameters.get('tgt_config')
        if src_config and tgt_config:
            raw_gen = OpusFilter._read_hf_cross_config(
                parameters['dataset'], src_config, tgt_config,
                src_field, tgt_field, split,
                parameters['id_field'], newline_replacement)
        else:
            raw_gen = OpusFilter._read_hf_single_config(
                parameters['dataset'], parameters.get('config'),
                src_field, tgt_field, src_lang, tgt_lang,
                split, newline_replacement)
        pair_gen = OpusFilter._slice_pairs(raw_gen, parameters.get('slice'))
        preprocessors = parameters.get('preprocessors', [])
        if preprocessors:
            from .pipeline import PreprocessorPipeline
            preprocess_pipe = PreprocessorPipeline.from_config(
                preprocessors, workdir=output_dir)
            pair_gen = preprocess_pipe.process(pair_gen)
        filters = parameters.get('filters', [])
        if filters:
            counter = _IterCount(pair_gen)
            pair_gen = OpusFilter._apply_filters(
                counter, filters, output_dir,
                filterfalse=parameters.get('filterfalse', False),
                with_scores=bool(score_out))
        else:
            counter = None
        written = OpusFilter._write_pairs(
            pair_gen, [src_out, tgt_out], score_output=score_out, limit=limit)
        if counter is not None:
            pct = (1 - written / counter.count) * 100 if counter.count else 0
            logger.info("hf_read: %d pairs processed, %d written (%.1f%% rejected)",
                        counter.count, written, pct)
        else:
            logger.info("hf_read: %d pairs written", written)
        os._exit(0)

    @staticmethod
    def _read_hf_single_config(dataset_name, config, src_field, tgt_field,
                                src_lang, tgt_lang, split,
                                newline_replacement=' '):
        """Yield (src, tgt) text pairs from a single Hugging Face dataset config"""
        from datasets import load_dataset
        dataset = load_dataset(
            dataset_name, config, split=split, streaming=True)
        for example in dataset:
            if src_lang and tgt_lang and 'translation' in example and isinstance(
                    example['translation'], dict):
                src_text = example['translation'][src_lang]
                tgt_text = example['translation'][tgt_lang]
            else:
                src_text = example[src_field]
                tgt_text = example[tgt_field]
            src_text = src_text.rstrip()
            tgt_text = tgt_text.rstrip()
            if newline_replacement is not None:
                src_text = src_text.replace('\n', newline_replacement)
                tgt_text = tgt_text.replace('\n', newline_replacement)
            yield src_text, tgt_text

    @staticmethod
    def _read_hf_cross_config(dataset_name, src_config, tgt_config,
                                src_field, tgt_field, split, id_field,
                                newline_replacement=' '):
        """Yield (src, tgt) pairs from Hugging Face cross-config merge-join.

        Both configs must be sorted by *id_field*.  Records whose ID
        appears in only one side are silently skipped.
        """
        from datasets import load_dataset
        src_dataset = load_dataset(
            dataset_name, src_config, split=split, streaming=True)
        tgt_dataset = load_dataset(
            dataset_name, tgt_config, split=split, streaming=True)
        src_it = iter(src_dataset)
        tgt_it = iter(tgt_dataset)
        src_only = 0
        tgt_only = 0
        try:
            src_ex = next(src_it)
            tgt_ex = next(tgt_it)
        except StopIteration:
            return
        while True:
            src_id = src_ex[id_field]
            tgt_id = tgt_ex[id_field]
            if src_id == tgt_id:
                src_text = src_ex[src_field].rstrip()
                tgt_text = tgt_ex[tgt_field].rstrip()
                if newline_replacement is not None:
                    src_text = src_text.replace('\n', newline_replacement)
                    tgt_text = tgt_text.replace('\n', newline_replacement)
                yield src_text, tgt_text
                try:
                    src_ex = next(src_it)
                    tgt_ex = next(tgt_it)
                except StopIteration:
                    break
            elif src_id < tgt_id:
                src_only += 1
                try:
                    src_ex = next(src_it)
                except StopIteration:
                    break
            else:
                tgt_only += 1
                try:
                    tgt_ex = next(tgt_it)
                except StopIteration:
                    break
        if src_only:
            logger.info("Skipped %d source-only rows (no ID match in target)",
                        src_only)
        if tgt_only:
            logger.info("Skipped %d target-only rows (no ID match in source)",
                        tgt_only)

    @staticmethod
    def pair_generator(*filenames, tokenizers=None):
        """Yield and optionally tokenize sentence pairs from given files

        Files ending with ``.jsonl`` are parsed transparently via
        :func:`text_file_open`.
        """
        if tokenizers is None:
            tokenizers = [None] * len(filenames)
        tokenize_funcs = [tokenization.get_tokenize(tokenizer) for tokenizer in tokenizers]
        files = [text_file_open(fname) for fname in filenames]
        lines = [f.readline() for f in files]
        while all(lines):
            yield tuple(tokenize(line.rstrip()) for tokenize, line in zip(tokenize_funcs, lines))
            lines = [f.readline() for f in files]
        for fobj in files:
            fobj.close()

    @staticmethod
    def _close_files(*files):
        """Close multiple file objects"""
        for fobj in files:
            fobj.close()

    @staticmethod
    def _get_score_output(parameters, output_dir, step=None):
        """Return the score output path, validating the filters parameter"""
        score_output = parameters.get('score_output')
        if score_output and step and not parameters.get('filters'):
            raise ConfigurationError(f"score_output requires filters in {step}")
        return os.path.join(output_dir, score_output) if score_output else None

    @staticmethod
    def _outputs_exist(outfiles, overwrite):
        """Return True if all existing output files can be skipped"""
        return not overwrite and all(
            os.path.isfile(fname) for fname in outfiles if fname is not None)

    @staticmethod
    def _slice_pairs(pairs, dataslice):
        """Yield a slice of an iterable defined by start, stop, and step"""
        if not dataslice:
            return pairs
        return itertools.islice(
            pairs, dataslice.get('start', 0), dataslice.get('stop'),
            dataslice.get('step', 1))

    @staticmethod
    def _apply_filters(pairs, filters, workdir, filterfalse=False,
                       with_scores=False, chunksize=None, progress=False):
        """Apply a filter pipeline to a pair generator"""
        filter_pipe = pipeline.FilterPipeline.from_config(filters, workdir=workdir)
        if chunksize is not None:
            filter_pipe.chunksize = chunksize
        if with_scores:
            return filter_pipe.filter_with_scores(pairs, filterfalse=filterfalse)
        if filterfalse:
            return filter_pipe.filterfalse(pairs)
        if progress:
            pairs = tqdm(pairs)
        return filter_pipe.filter(pairs)

    @classmethod
    def _write_pairs(cls, pairs, outfiles, score_output=None, limit=None,
                     flush=False, progress=None):
        """Write text pairs and optional filter scores to files

        ``pairs`` yields either text pairs or ``(pair, scores)`` tuples
        if ``score_output`` is set. Returns the number of written pairs.
        """
        outfobjs = [text_file_open(fname, 'w') for fname in outfiles]
        score_fobj = file_open(score_output, 'w') if score_output else None
        written = 0
        try:
            for item in pairs:
                if score_fobj is not None:
                    pair, scores = item
                else:
                    pair = item
                for text, fobj in zip(pair, outfobjs):
                    fobj.write(text + '\n')
                    if flush:
                        fobj.flush()
                if score_fobj is not None:
                    cls._write_jsonl_line(score_fobj, scores)
                    score_fobj.flush()
                written += 1
                if progress is not None:
                    progress(written)
                if limit and written >= limit:
                    break
        finally:
            if score_fobj is not None:
                score_fobj.close()
            cls._close_files(*outfobjs)
        return written

    @ParallelWrapper({'inputs', 'outputs', 'filters', 'filterfalse', 'limit', 'score_output'},
                     extra_outputs={'score_output'})
    def filter_data(self, parameters, overwrite=False):
        """Write sentences to file if they pass given filters"""
        # no need to check extra parameters, they are checked in the parallel wrapper
        outfiles = [os.path.join(self.output_dir, fname) for fname in parameters['outputs']]
        infiles = [os.path.join(self.output_dir, fname) for fname in parameters['inputs']]
        score_out = self._get_score_output(parameters, self.output_dir)
        if len(outfiles) != len(infiles):
            raise ConfigurationError("Number of input and output files should match in sort")
        if self._outputs_exist(outfiles + [score_out], overwrite):
            logger.info("Output files exists, skipping step")
            return
        pairs_gen = self.pair_generator(*infiles)
        filterfalse = parameters.get('filterfalse', False)
        pairs = self._apply_filters(
            pairs_gen, parameters['filters'], self.output_dir,
            filterfalse=filterfalse, with_scores=bool(score_out),
            chunksize=self.chunksize, progress=True)
        limit = parameters.get('limit')
        log_progress = not sys.stderr.isatty()
        log_interval = 100000

        def _log_progress(written):
            if log_progress and written % log_interval == 0:
                logger.info("filter: %d accepted pairs written", written)

        written = self._write_pairs(
            pairs, outfiles, score_output=score_out, limit=limit,
            flush=True, progress=_log_progress)
        if log_progress and (written % log_interval != 0 or written == 0):
            logger.info("filter: %d accepted pairs written", written)

    def concatenate(self, parameters, overwrite=False):
        """Concatenate files"""
        self._check_extra_parameters({'inputs', 'output'}, parameters)
        outfile = os.path.join(self.output_dir, parameters['output'])
        if not overwrite and os.path.isfile(outfile):
            logger.info("Output file exists, skipping step")
            return
        with text_file_open(outfile, 'w') as outf:
            for infile in parameters['inputs']:
                logger.info("opening %s", os.path.join(self.output_dir, infile))
                with text_file_open(os.path.join(self.output_dir, infile)) as inf:
                    for line in inf:
                        outf.write(line.rstrip() + '\n')

    @staticmethod
    def _get_total_lines(fname):
        """Return number of lines in file"""
        with file_open(fname) as fobj:
            total = -1
            for total, _ in tqdm(enumerate(fobj)):
                pass
        return total + 1

    @staticmethod
    def _yield_subset(iterable, indices):
        """Yield items for which the indices match"""
        if not indices:
            return
        remaining = sorted(indices, reverse=True)
        cur = remaining.pop()
        for idx, item in tqdm(enumerate(iterable)):
            if idx == cur:
                yield item
                if remaining:
                    cur = remaining.pop()
                else:
                    return

    def get_subset(self, parameters, overwrite=False):
        """Get random subset of parallel data

        Keeps the order of lines, unless if shuffle_subset is True in
        parameters, in which case the target lines will be in a random
        order.

        """
        self._check_extra_parameters({'inputs', 'outputs', 'seed', 'size', 'shuffle_subset'}, parameters)
        outfiles = [os.path.join(self.output_dir, fname) for fname in parameters['outputs']]
        infiles = [os.path.join(self.output_dir, fname) for fname in parameters['inputs']]
        if len(outfiles) != len(infiles):
            raise ConfigurationError("Number of input and output files should match in sort")
        if not overwrite and all(os.path.isfile(outfile) for outfile in outfiles):
            logger.info("Output files exists, skipping step")
            return
        random.seed(parameters.get('seed', None))
        size = parameters['size']
        shuffle_subset = parameters.get('shuffle_subset', False)
        total = self._get_total_lines(infiles[0])
        logger.info("Sampling subset of %s lines from total %s lines", size, total)
        if total < size:
            logger.warning("Number of lines (%s) is smaller than requested size (%s)", total, size)
            for infname, outfname in zip(infiles, outfiles):
                with text_file_open(infname) as inf, text_file_open(outfname, 'w') as outf:
                    for line in inf:
                        outf.write(line)
        elif shuffle_subset:
            sample = random.sample(range(total), size)
            with text_file_open(infiles[0]) as inf, text_file_open(outfiles[0], 'w') as outf:
                for line in self._yield_subset(inf, sample):
                    outf.write(line)
            for infname, outfname in zip(infiles[1:], outfiles[1:]):
                with text_file_open(infname) as inf:
                    lines = list(self._yield_subset(inf, sample))
                random.shuffle(lines)
                with text_file_open(outfname, 'w') as outf:
                    for line in lines:
                        outf.write(line)
        else:
            sample = random.sample(range(total), size)
            for infname, outfname in zip(infiles, outfiles):
                with text_file_open(infname) as inf, \
                     text_file_open(outfname, 'w') as outf:
                    for line in self._yield_subset(inf, sample):
                        outf.write(line)

    def train_bpe(self, parameters, overwrite=False):
        """Train morphological segmentation using Byte-Pair Encoding (BPE)"""
        self._check_extra_parameters({'model', 'input', 'symbols', 'min_frequency', 'num_workers'}, parameters)
        model_out = os.path.join(self.output_dir, parameters['model'])
        if not overwrite and os.path.isfile(model_out):
            logger.info("Output file exists, skipping step")
            return
        subwords.BPESegmentation.train(
            os.path.join(self.output_dir, parameters['input']), model_out, parameters.get('symbols', 10000),
            min_frequency=parameters.get('min_frequency', 2), num_workers=parameters.get('num_workers', 1))

    def train_morfessor(self, parameters, overwrite=False):
        """Train morphological segmentation using Morfessor"""
        self._check_extra_parameters({'model', 'input', 'corpusweight', 'min_frequency', 'dampening', 'seed',
                                      'use_skips', 'forcesplit_list', 'nosplit_re'}, parameters)
        model_out = os.path.join(self.output_dir, parameters['model'])
        if not overwrite and os.path.isfile(model_out):
            logger.info("Output file exists, skipping step")
            return
        subwords.MorfessorSegmentation.train(
            os.path.join(self.output_dir, parameters['input']), model_out,
            corpusweight=parameters.get('corpusweight', 1.0),
            min_frequency=parameters.get('min_frequency', 1),
            dampening=parameters.get('dampening', 'log'),
            seed=parameters.get('seed'),
            use_skips=parameters.get('use_skips', True),
            forcesplit_list=parameters.get('forcesplit_list'),
            nosplit_re=parameters.get('nosplit_re'))

    def train_ngram(self, parameters, overwrite=False):
        """Train an n-gram language model"""
        self._check_extra_parameters({'model', 'data', 'parameters'}, parameters)
        model_out = os.path.join(self.output_dir, parameters['model'])
        if not overwrite and os.path.isfile(model_out):
            logger.info("Output file exists, skipping step")
            return
        data_name = parameters['data']
        lmtoken_params = lm.join_workdir_to_lm_paths(parameters['parameters'], self.output_dir)
        tokenizer = lm.LMTokenizer(**lmtoken_params)
        with tempfile.NamedTemporaryFile('w+b', suffix='.seg.gz') as segfile:
            num = 0
            with file_open(os.path.join(self.output_dir, data_name), 'r') as infile, \
                 file_open(os.path.join(self.output_dir, segfile.name), 'w') as outfile:
                for num, line in enumerate(tqdm(infile)):
                    tokens = tokenizer.tokenize(line.strip())
                    outfile.write(' '.join(tokens) + '\n')
            if num == 0:
                raise OpusFilterRuntimeError(f"No training data available in {data_name}")
            lm.train(os.path.join(self.output_dir, segfile.name), model_out,
                     **parameters['parameters'])

    def train_alignment(self, parameters, overwrite=False):
        """Train eflomal alignment priors"""
        self._check_extra_parameters({'src_data', 'tgt_data', 'scores', 'parameters', 'output'}, parameters)
        self._check_extra_parameters({'src_tokenizer', 'tgt_tokenizer', 'model'}, parameters.get('parameters'))
        model_out = os.path.join(self.output_dir, parameters['output'])
        if not overwrite and os.path.isfile(model_out):
            logger.info("Output file exists, skipping step")
            return
        word_alignment.make_priors(
            os.path.join(self.output_dir, parameters['src_data']),
            os.path.join(self.output_dir, parameters['tgt_data']),
            model_out, model=parameters['parameters'].get('model', 3),
            score_file=os.path.join(self.output_dir, parameters['scores']) if 'scores' in parameters else None,
            src_tokenizer=parameters['parameters'].get('src_tokenizer', None),
            tgt_tokenizer=parameters['parameters'].get('tgt_tokenizer', None))

    def train_nearest_neighbors(self, parameters, overwrite=False):
        """Train model for querying nearest neighbors"""
        model_out = os.path.join(self.output_dir, parameters['output'])
        if not overwrite and os.path.isfile(model_out):
            logger.info("Output file exists, skipping step")
            return
        infiles = [os.path.join(self.output_dir, fname) for fname in parameters['inputs']]
        model = embeddings.ParallelNearestNeighbors(
            input_files=infiles, languages=parameters['languages'],
            n_neighbors=parameters.get('n_neighbors', 4), algorithm=parameters.get('algorithm', 'brute'),
            metric=parameters.get('metric', 'cosine'))
        with open(model_out, 'wb') as model_file:
            pickle.dump(model, model_file)

    @staticmethod
    def _write_jsonl_line(fobj, obj):
        """Write one object to an open file as a JSON line"""
        try:
            fobj.write(json.dumps(obj, sort_keys=True)+'\n')
        except TypeError as err:
            logger.error("Could not convert to JSON: %s", obj)
            raise err

    @classmethod
    def _write_jsonl(cls, objects, fname):
        """Write objects to file as JSON lines"""
        with file_open(fname, 'w') as fobj:
            for obj in objects:
                cls._write_jsonl_line(fobj, obj)

    @staticmethod
    def _read_jsonl(fname):
        """Return a generator for items in JSON lines file"""
        with file_open(fname, 'r') as fobj:
            for line in fobj:
                yield json.loads(line)

    @ParallelWrapper({'inputs', 'output', 'filters', 'with_decision'})
    def score_data(self, parameters, overwrite=False):
        """Score language data based on given filters"""
        # no need to check extra parameters, they are checked in the parallel wrapper
        infiles = [os.path.join(self.output_dir, fname) for fname in parameters['inputs']]
        score_out = os.path.join(self.output_dir, parameters['output'])
        if not overwrite and os.path.isfile(score_out):
            logger.info("Output file exists, skipping step")
            return
        with_decision = parameters.get('with_decision', False)
        filter_pipe = pipeline.FilterPipeline.from_config(parameters['filters'], workdir=self.output_dir)
        filter_pipe.chunksize = self.chunksize
        scores_gen = filter_pipe.score(self.pair_generator(*infiles), with_decision=with_decision)
        self._write_jsonl(scores_gen, score_out)

    def train_classifier(self, parameters, overwrite=False):
        """Train classifier for scored sentence pairs"""
        from . import classifier
        self._check_extra_parameters(
            {'model', 'training_scores', 'dev_scores', 'model_type', 'model_parameters',
             'features', 'optimization', 'criterion'}, parameters)
        model_out = os.path.join(self.output_dir, parameters['model'])
        if not overwrite and os.path.isfile(model_out):
            logger.info("Output file exists, skipping step")
            return
        trainer = classifier.TrainClassifier(
            training_scores=os.path.join(self.output_dir, parameters['training_scores']),
            dev_scores=os.path.join(self.output_dir, parameters['dev_scores']) if 'dev_scores' in parameters else None,
            model_type=parameters.get('model_type'),
            model_parameters=parameters.get('model_parameters'),
            features=parameters['features']
        )
        model, value, features, initial_params = trainer.find_best_model(
            parameters['criterion'], **parameters.get('optimization', {}))
        self._write_jsonl(list(initial_params.items()), './initial_params.jsonl')
        logger.info('Best model has %s: %s', parameters['criterion'], value)
        logger.info('And feature cutoffs: \n\t%s',
                    '\n\t'.join(str(item) for item in features.items()))
        logger.info('And weights: \n\t%s',
                    '\n\t'.join(str(item) for item in model.weights()))
        logger.info('Saving best model to %s', model_out)
        with open(model_out, 'wb') as model_file:
            pickle.dump(model, model_file)

    def classify(self, parameters, overwrite=False):
        """Assign classifier probabilities and/or labels to scored sentence pairs"""
        self._check_extra_parameters(
            {'scores', 'model', 'output_labels', 'output_probabilities', 'true_label', 'chunksize'}, parameters)
        labels_out = os.path.join(
            self.output_dir, parameters['output_labels']) \
            if 'output_labels' in parameters else None
        probs_out = os.path.join(
            self.output_dir, parameters['output_probabilities']) \
            if 'output_probabilities' in parameters else None
        if (not overwrite and
                (labels_out is None or os.path.isfile(labels_out)) and
                (probs_out is None or os.path.isfile(probs_out))):
            logger.info("Output files exists, skipping step")
            return
        model_in = os.path.join(self.output_dir, parameters['model'])
        with open(model_in, 'rb') as model_file:
            model = pickle.load(model_file)
        scores_in = os.path.join(self.output_dir, parameters['scores'])
        true_label = parameters.get('true_label', None)
        chunksize = parameters.get('chunksize', 100000)
        if labels_out:
            model.write_preds(scores_in, labels_out, true_label, chunksize=chunksize)
        if probs_out:
            model.write_probs(scores_in, probs_out, true_label, chunksize=chunksize)

    @staticmethod
    def _read_values(fobj, key=None, conv=None, combine=None):
        """Return a generator for values in score file

        The file should contain one JSON object per line. If the line
        cannot be interpreted as a JSON object, it is taken as a
        string. If conv is not None, conv(value) is yielded instead of
        the plain value. Values of multiple keys are combined with the
        given operator from the operator module, or returned as a list
        if combine is None.

        """
        if combine and not hasattr(operator, combine):
            raise ConfigurationError(f"Combine operator {combine} not found in the operator module")
        for line in fobj:
            try:
                val = json.loads(line)
            except json.decoder.JSONDecodeError:
                val = line
            if isinstance(key, str):
                val = dict_get(key, val)
                if conv is not None:
                    val = conv(val)
            elif isinstance(key, (list, tuple)):
                val = [dict_get(k, val) for k in key]
                if conv is not None:
                    val = [conv(v) for v in val]
                if combine:
                    oper = getattr(operator, combine)
                    val = functools.reduce(oper, val)
            yield val

    def sort_files(self, parameters, overwrite=False):
        """Sort file(s) by values read from other file"""
        import numpy as np
        self._check_extra_parameters(
            {'inputs', 'outputs', 'key', 'type', 'values', 'combine_operator', 'reverse'}, parameters)
        outfiles = [os.path.join(self.output_dir, fname) for fname in parameters['outputs']]
        infiles = [os.path.join(self.output_dir, fname) for fname in parameters['inputs']]
        if len(outfiles) != len(infiles):
            raise ConfigurationError("Number of input and output files should match in sort")
        if not overwrite and all(os.path.isfile(outfile) for outfile in outfiles):
            logger.info("Output files exists, skipping step")
            return
        valuefile = os.path.join(self.output_dir, parameters['values'])
        typeconv = parameters.get('type')
        if typeconv is not None:
            typeconv = {'float': float, 'int': int, 'str': str}[typeconv]
        with file_open(valuefile, 'r') as fobj:
            logger.info("Reading values from %s", valuefile)
            values = list(tqdm(self._read_values(
                fobj, key=parameters.get('key'), conv=typeconv, combine=parameters.get('combine_operator'))))
            order = list(np.argsort(values))
            if parameters.get('reverse', False):
                order.reverse()
        for infile, outfile in zip(infiles, outfiles):
            logger.info("Sorting file %s", infile)
            with text_file_open(infile, 'r') as fobj:
                lines = [line.rstrip() for line in tqdm(fobj)]
            with text_file_open(outfile, 'w') as fobj:
                for idx in tqdm(order):
                    fobj.write(lines[idx] + '\n')

    def join_scores(self, parameters, overwrite=False):
        """Join score files

        If a list of keys is provided, the input objects are inserted
        under the corresponding key. If the keys are not provided, or
        corresponding key is None, output object will be updated with
        the input object and existing keys will be overwritten.

        """
        def _gen(inputs, keys):
            """Generator for output objects"""
            for objects in zip(*inputs):
                new = {}
                for idx, obj in enumerate(objects):
                    if keys and keys[idx] is not None:
                        dict_set(keys[idx], obj, new)
                    else:
                        new.update(obj)
                yield new

        self._check_extra_parameters({'inputs', 'output', 'keys'}, parameters)
        outfile = os.path.join(self.output_dir, parameters['output'])
        if not overwrite and os.path.isfile(outfile):
            logger.info("Output file exists, skipping step")
            return
        infiles = [os.path.join(self.output_dir, fname) for fname in parameters['inputs']]
        keys = parameters.get('keys')
        if keys and len(keys) != len(infiles):
            raise ConfigurationError("Number of keys and input files should match in join")
        inputs = [self._read_jsonl(fname) for fname in infiles]
        self._write_jsonl(_gen(inputs, keys), outfile)

    def slice(self, parameters, overwrite=False):
        """Take slice from file(s)"""
        self._check_extra_parameters({'inputs', 'outputs', 'start', 'stop', 'step'}, parameters)
        outfiles = [os.path.join(self.output_dir, fname) for fname in parameters['outputs']]
        infiles = [os.path.join(self.output_dir, fname) for fname in parameters['inputs']]
        if len(outfiles) != len(infiles):
            raise ConfigurationError("Number of input and output files should match in head")
        if not overwrite and all(os.path.isfile(outfile) for outfile in outfiles):
            logger.info("Output files exists, skipping step")
            return
        for infile, outfile in zip(infiles, outfiles):
            logger.info("Processing file %s", infile)
            with text_file_open(infile, 'r') as inf, text_file_open(outfile, 'w') as outf:
                for line in tqdm(self._slice_pairs(inf, parameters)):
                    outf.write(line)

    def head(self, parameters, overwrite=False):
        """Take the first n lines from file(s)"""
        self._check_extra_parameters({'inputs', 'outputs', 'n'}, parameters)
        outfiles = [os.path.join(self.output_dir, fname) for fname in parameters['outputs']]
        infiles = [os.path.join(self.output_dir, fname) for fname in parameters['inputs']]
        if len(outfiles) != len(infiles):
            raise ConfigurationError("Number of input and output files should match in head")
        if not overwrite and all(os.path.isfile(outfile) for outfile in outfiles):
            logger.info("Output files exists, skipping step")
            return
        num = parameters['n']
        for infile, outfile in zip(infiles, outfiles):
            logger.info("Processing file %s", infile)
            with text_file_open(infile, 'r') as inf, text_file_open(outfile, 'w') as outf:
                for line in tqdm(itertools.islice(inf, num)):
                    outf.write(line)

    def tail(self, parameters, overwrite=False):
        """Take the last n lines from file(s)"""
        self._check_extra_parameters({'inputs', 'outputs', 'n'}, parameters)
        outfiles = [os.path.join(self.output_dir, fname) for fname in parameters['outputs']]
        infiles = [os.path.join(self.output_dir, fname) for fname in parameters['inputs']]
        if len(outfiles) != len(infiles):
            raise ConfigurationError("Number of input and output files should match in head")
        if not overwrite and all(os.path.isfile(outfile) for outfile in outfiles):
            logger.info("Output files exists, skipping step")
            return
        num = parameters['n']
        for infile, outfile in zip(infiles, outfiles):
            logger.info("Processing file %s", infile)
            with text_file_open(infile, 'r') as inf, text_file_open(outfile, 'w') as outf:
                tmp = []
                for line in tqdm(inf):
                    tmp.append(line)
                    if len(tmp) > num:
                        tmp.pop(0)
                for line in tmp:
                    outf.write(line)

    @classmethod
    def _multipair_gen(cls, lists_of_files):
        """Generator for lines in lists of parallel files"""
        infs = [[text_file_open(infile) for infile in infiles] for infiles in lists_of_files]
        lines = [[fobj.readline() for fobj in flist] for flist in infs]
        while all(line for linelist in lines for line in linelist):
            yield lines
            lines = [[fobj.readline() for fobj in flist] for flist in infs]
        for folist in infs:
            cls._close_files(*folist)

    def product(self, parameters, overwrite=False):
        """Sample a product of segments from lists of alternative files"""
        self._check_extra_parameters({'inputs', 'outputs', 'k', 'seed', 'skip_empty', 'skip_duplicates'}, parameters)
        infilelists = [
            [os.path.join(self.output_dir, fname) for fname in filelist]
            for filelist in parameters['inputs']
        ]
        outfiles = [
            os.path.join(self.output_dir, fname) for fname in parameters['outputs']
        ]
        if len(outfiles) != len(infilelists):
            raise ConfigurationError(
                "Number of input file lists and output files should match in product")
        if not overwrite and all(os.path.isfile(outfile) for outfile in outfiles):
            logger.info("Output files exists, skipping step")
            return
        skip_empty = parameters.get('skip_empty', True)
        skip_duplicates = parameters.get('skip_duplicates', True)
        sample_k = parameters.get('k', None)
        random.seed(parameters.get('seed', None))
        outfs = [text_file_open(outfile, 'w') for outfile in outfiles]
        for lines in tqdm(self._multipair_gen(infilelists)):
            if skip_empty:
                lines = [
                    [line for line in linelist if line.strip()]
                    for linelist in lines
                ]
            if skip_duplicates:
                lines = [sorted(set(linelist)) for linelist in lines]
            product = list(itertools.product(*lines))
            if sample_k is not None:
                random.shuffle(product)
                product = product[:sample_k]
            for pair in product:
                for fobj, line in zip(outfs, pair):
                    fobj.write(line)

    @staticmethod
    def _lines_to_files(lines, outfiles):
        """Write Nth line to Nth output file"""
        for idx, line in enumerate(lines):
            outfiles[idx].write(line)

    def split(self, parameters, overwrite=False):
        """Split parallel files to two subsets"""
        self._check_extra_parameters(
            {'inputs', 'outputs', 'outputs_2', 'divisor', 'threshold', 'compare', 'hash', 'seed'}, parameters)
        outfiles = [os.path.join(self.output_dir, fname) for fname in parameters['outputs']]
        outfiles_2 = [os.path.join(self.output_dir, fname) for fname in parameters['outputs_2']] \
            if 'outputs_2' in parameters else []
        infiles = [os.path.join(self.output_dir, fname) for fname in parameters['inputs']]
        if len(outfiles) != len(infiles) or (outfiles_2 and len(outfiles_2) != len(infiles)):
            raise ConfigurationError("Number of input and output files should match in split")
        if not overwrite and all(os.path.isfile(outfile) for outfile in outfiles + outfiles_2):
            logger.info("Output files exists, skipping step")
            return
        divisor = parameters['divisor']
        threshold = parameters.get('threshold', 1)
        hasher = segment_hash.SegmentHasher(
            compare=parameters.get('compare', 'all'),
            method=parameters.get('hash', 'xxh64'),
            hashseed=parameters.get('seed', 0)
        )
        infs = [text_file_open(fname) for fname in infiles]
        outfs = [text_file_open(fname, 'w') for fname in outfiles]
        outfs_2 = [text_file_open(fname, 'w') for fname in outfiles_2]
        hits = 0
        total = 0
        for lines in tqdm(zip(*infs)):
            total += 1
            if hasher.apply(lines) % divisor < threshold:
                hits += 1
                self._lines_to_files(lines, outfs)
            elif outfs_2:
                self._lines_to_files(lines, outfs_2)
        logger.info("Split %d lines to %s (%.2f%%) and %d (%.2f%%) lines",
                    total, hits, 100 * hits / total, total - hits, 100 * (total - hits) / total)
        self._close_files(*infs)
        self._close_files(*outfs)
        if outfs_2:
            self._close_files(*outfs_2)

    @classmethod
    def _hash_counter(cls, files, hasher):
        """Collect hash values from segment pairs in files"""
        infs = [text_file_open(infile) for infile in files]
        counter = collections.Counter(hasher.apply(lines) for lines in tqdm(zip(*infs)))
        cls._close_files(*infs)
        return counter

    def remove_duplicates(self, parameters, overwrite=False):
        """Remove duplicates from parallel lines in files"""
        self._check_extra_parameters(
            {'inputs', 'outputs', 'compare', 'hash', 'letters_only', 'letter_words_only',
             'lowercase', 'tokenizers', 'overlap'}, parameters)
        outfiles = [os.path.join(self.output_dir, fname) for fname in parameters['outputs']]
        infiles = [os.path.join(self.output_dir, fname) for fname in parameters['inputs']]
        if len(outfiles) != len(infiles):
            raise ConfigurationError(
                "Number of input and output files should match in remove_duplicates")
        if not overwrite and all(os.path.isfile(outfile) for outfile in outfiles):
            logger.info("Output files exists, skipping step")
            return
        hasher = segment_hash.SegmentHasher(
            compare=parameters.get('compare', 'all'),
            method=parameters.get('hash', 'xxh64'),
            letters_only=parameters.get('letters_only', False),
            letter_words_only=parameters.get('letter_words_only', False),
            lowercase=parameters.get('lowercase', False),
            tokenizers=parameters.get('tokenizers')
        )
        infs = [text_file_open(infile) for infile in infiles]
        outfs = [text_file_open(outfile, 'w') for outfile in outfiles]
        overlap = parameters.get('overlap', None)
        if overlap:
            overlap_counter = self._hash_counter(overlap, hasher)
            logger.info("Collected %s types from %s tokens", len(overlap_counter), sum(overlap_counter.values()))
        counter = collections.Counter()
        removed_entries = 0
        total = 0
        for lines in tqdm(zip(*infs)):
            total += 1
            key = hasher.apply(lines)
            if overlap:
                if key in overlap_counter:
                    counter[key] += 1
                    removed_entries += 1
                    continue
            else:
                counter[key] += 1
                if counter[key] > 1:
                    removed_entries += 1
                    continue
            self._lines_to_files(lines, outfs)
        logger.info("Removed %d / %d = %.2f%% duplicate lines (duplicate types: %d)",
                    removed_entries, total, 100 * removed_entries / total if total > 0 else 0,
                    sum(1 for c in counter.values() if c > 1))
        self._close_files(*infs)
        self._close_files(*outfs)

    def unzip(self, parameters, overwrite=False):
        """Unzip parallel segments joined in a single file into multiple files"""
        self._check_extra_parameters({'input', 'outputs', 'separator', 'columns'}, parameters)
        infile = os.path.join(self.output_dir, parameters['input'])
        outfiles = [os.path.join(self.output_dir, fname) for fname in parameters['outputs']]
        if not overwrite and all(os.path.isfile(outfile) for outfile in outfiles):
            logger.info("Output file exists, skipping step")
            return
        separator = parameters['separator']
        columns = parameters.get('columns')

        # Validate columns parameter if provided
        if columns is not None:
            if len(columns) != len(outfiles):
                raise ConfigurationError(f"Number of column indices ({len(columns)}) must match number of output files ({len(outfiles)})")
            # Check if columns are valid indices
            if not all(isinstance(col, int) and col >= 0 for col in columns):
                raise ConfigurationError("All column indices must be non-negative integers")

        outfs = [text_file_open(outfile, 'w') for outfile in outfiles]
        with text_file_open(infile, 'r') as inf:
            for idx, line in tqdm(enumerate(inf)):
                parts = line.split(separator)

                # If columns is specified, extract only those columns
                if columns is not None:
                    # Check if all requested columns exist
                    max_col = max(columns)
                    if len(parts) <= max_col:
                        raise OpusFilterRuntimeError(
                            f"Column {max_col} does not exist in line {idx} (has {len(parts)} columns)")
                    selected_parts = [parts[col] for col in columns]
                else:
                    # Use all parts if no columns specified
                    selected_parts = parts

                # Validate number of parts matches output files
                if len(selected_parts) != len(outfiles):
                    raise OpusFilterRuntimeError(
                        f"Number of selected parts ({len(selected_parts)}) does not match number of output "
                        f"files ({len(outfiles)}) in line {idx}")

                for part, outf in zip(selected_parts, outfs):
                    outf.write(part.strip() + '\n')

    @ParallelWrapper({'inputs', 'outputs', 'preprocessors'})
    def preprocess(self, parameters, overwrite=False):
        """Run preprocessors on text data"""
        # no need to check extra parameters, they are checked in the parallel wrapper
        outfiles = [os.path.join(self.output_dir, fname) for fname in parameters['outputs']]
        infiles = [os.path.join(self.output_dir, fname) for fname in parameters['inputs']]
        if len(outfiles) != len(infiles):
            raise ConfigurationError("Number of input and output files should match in preprocess")
        if not overwrite and all(os.path.isfile(outfile) for outfile in outfiles):
            logger.info("Output files exists, skipping step")
            return
        preprocess_pipe = pipeline.PreprocessorPipeline.from_config(parameters['preprocessors'], workdir=self.output_dir)
        pairs = preprocess_pipe.process(self.pair_generator(*infiles))
        outfileobjs = [text_file_open(fname, 'w') for fname in outfiles]
        for pair in tqdm(pairs):
            for item, fobj in zip(pair, outfileobjs):
                fobj.write(item + '\n')
                fobj.flush()
        self._close_files(*outfileobjs)

    def download_file(self, parameters, overwrite=False):
        """Download file"""
        self._check_extra_parameters({'output', 'url'}, parameters)
        outfile = os.path.join(self.output_dir, parameters['output'])
        if not overwrite and os.path.isfile(outfile):
            logger.info("Output file exists, skipping step")
            return
        file_download(parameters['url'], outfile)

    def write_to_file(self, parameters, overwrite=False):
        """Write specified data to file"""
        self._check_extra_parameters({'output', 'data'}, parameters)
        outfile = os.path.join(self.output_dir, parameters['output'])
        if not overwrite and os.path.isfile(outfile):
            logger.info("Output file exists, skipping step")
            return
        data = parameters.get('data', '')
        with file_open(outfile, 'w') as outf:
            outf.write(data)
