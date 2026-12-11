#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import pandas as pd
import time
from collections.abc import Callable, Iterable
from multiprocessing import Pool
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from multiprocessing.queues import Queue

    import pyarrow as pa

# A parser turns one log line into a list of row dicts (empty if it does not match).
Parser = Callable[[str], list[dict]]
# One chunked-engine work item: (log, start byte, end byte, parsers, column
# filters, line markers, start_tir, end_tir, ref_t0).
ChunkTask = tuple[str, int, int, list[Parser], list[list[str] | None], list[str | None],
                  float | None, float | None, int | None]

# Default parse engine when neither the Parsenator(engine=...) argument nor the
# AERIAL_POSTPROC_PARSE_ENGINE environment variable selects one. "legacy" keeps
# the sequential read-and-dispatch loop; "chunked" / "auto" enable the
# byte-range engine below where it is provably equivalent (see _use_chunked_engine).
DEFAULT_PARSE_ENGINE = "legacy"

# Marker substring that must be present in any line a parser can match, keyed by
# the parser function's __name__ (functools.partial is unwrapped). Verified
# against the compiled regexes in logparse.py. The marker is only a prefilter:
# a parser whose name is not listed here has no prefilter and is run on every
# line, which is always correct (just not faster). A listed marker MUST be a
# substring of every line the parser can match, or rows would be dropped.
PARSER_LINE_MARKERS = {
    'parse_ti_line': '{TI}',
    'parse_mti_line': '{mTI}',
    'parse_l2_times': 'L2A.PROCESSING_TIMES',
    'parse_tick_times': 'L2A.TICK_TIMES',
    'parse_gpu_setup_and_run': 'times ===>',
    'parse_new_compression_message': 'COMPRESSION DL',
    'parse_testmac_times': 'MAC.PROCESSING_TIMES',
}

# Streaming / early-stop tuning for the chunked engine. A worker reads its byte
# range in blocks and stops once a parsed row is this far past end_tir. The
# slack absorbs the bounded write-order disorder of the fmtlog background
# collector (it polls per-thread queues every ~100 ms, so nearby lines can be
# logged slightly out of time order); the sequential engine's own early exit
# tolerates less (about one 10k-line dispatch batch). The first block is small
# so a chunk that lies entirely beyond the window stops after one cheap read.
EARLY_STOP_SLACK_SEC = 2.0
FIRST_BLOCK_BYTES = 256 * 1024
BLOCK_BYTES = 8 * 1024 * 1024

# All-null column added to every chunk table and dropped after the merge. It
# carries the chunk's row count: a matched row whose column filter keeps none of
# its fields adds no values, and an Arrow table without columns holds no rows,
# so a chunk of only such rows would otherwise vanish. The sequential engine
# keeps one (empty) row per match. An all-null column stores no per-row data.
_ROW_PLACEHOLDER = '__parsenator_row__'


def _parser_marker(parser: Parser) -> str | None:
    """Return the prefilter marker for a parser, or None to run it on every line."""
    func = getattr(parser, 'func', parser)  # unwrap functools.partial
    name = getattr(func, '__name__', None)
    return PARSER_LINE_MARKERS.get(name)


def _pyarrow_supports_chunked() -> bool:
    """The chunked engine needs pyarrow >= 14: per-chunk tables can differ in
    column order, column presence, and numeric type (a parser may emit an int in
    one row flavor and a float in another), and only concat_tables
    promote_options="permissive" unifies all three the way
    pd.DataFrame(list_of_dicts) does. The pre-14 promote=True cannot (verified:
    it refuses int64 vs double)."""
    try:
        import pyarrow
        return tuple(int(x) for x in pyarrow.__version__.split('.')[:2]) >= (14, 0)
    except Exception:
        return False


def _chunk_parse_worker(task: ChunkTask) -> "list[pa.Table | None] | None":
    """Parse one byte range of a log into one Arrow table per parser.

    Reads the lines whose first byte lies in [start, end), routes each to the
    parsers whose marker is present, applies the same column filter and time
    filter as the sequential engine, and accumulates results column-wise in
    first-appearance order (to reproduce pd.DataFrame(list_of_dicts) column
    order). Returns a list aligned with parser_list; an entry is None when that
    parser produced no rows in this chunk. Returns None if the range holds a
    carriage return or a non-ASCII byte: the sequential engine reads in text
    mode (universal newlines, locale decoding), which this byte-level reader
    reproduces only for ASCII text without '\\r'.
    """
    import pyarrow as pa

    (log, start, end, parser_list, column_filter_list, markers,
     start_tir, end_tir, ref_t0) = task

    can_filter = (ref_t0 is not None and start_tir is not None and end_tir is not None)

    num = len(parser_list)
    col_order = [[] for _ in range(num)]     # column names in first-appearance order
    col_data = [dict() for _ in range(num)]  # column name -> list of values
    row_count = [0] * num
    filt_sets = [set(cf) if cf is not None else None for cf in column_filter_list]

    early_stop_tir = (end_tir + EARLY_STOP_SLACK_SEC) if can_filter else None
    past_window = False

    def handle_line(line: str) -> None:
        # Route the line to each parser whose marker is present; filter and
        # accumulate its rows. Sets past_window once any row lies beyond
        # end_tir + EARLY_STOP_SLACK_SEC (checked by the streaming loop below).
        nonlocal past_window
        for ii in range(num):
            marker = markers[ii]
            if marker is not None and marker not in line:
                continue
            filt = filt_sets[ii]
            for res in parser_list[ii](line):
                # Column filter first, then time filter (same order as the
                # sequential engine: parsing_func filters columns, then
                # apply_time_filter runs on the filtered rows).
                row = {k: v for k, v in res.items() if k in filt} if filt is not None else res
                if can_filter and 't0_timestamp' in row:
                    tir = (row['t0_timestamp'] - ref_t0) / 1e9
                    if early_stop_tir is not None and tir > early_stop_tir:
                        past_window = True
                    if tir < start_tir or tir > end_tir:
                        continue
                cd = col_data[ii]
                rc = row_count[ii]
                # Register newly seen columns in first-appearance order,
                # backfilling earlier rows with None.
                for k in row:
                    if k not in cd:
                        col_order[ii].append(k)
                        cd[k] = [None] * rc
                for k in col_order[ii]:
                    cd[k].append(row.get(k))
                row_count[ii] = rc + 1

    with open(log, 'rb') as fid:
        # A worker owns every line whose FIRST byte is in [start, end). Seeking
        # to start-1 and discarding one readline() aligns to the next full line
        # in both cases: if byte[start-1] == '\n' the readline() returns just
        # "\n" and we stand at `start` (that line is ours); otherwise it consumes
        # the partial line that belongs to the previous worker. Seeking to
        # `start` and skipping a line would drop a whole line whenever a boundary
        # lands exactly on a line start.
        if start > 0:
            fid.seek(start - 1)
            fid.readline()
        else:
            fid.seek(0)
        remaining = end - fid.tell()

        # Stream the range in blocks (instead of one slab) so the worker stops
        # reading once the log's approximately time-ordered lines are past the
        # window: in-window chunks stop shortly after end_tir, and chunks that
        # lie entirely beyond it stop after their first timestamped row. Lines
        # are split on '\n' only; with '\r' excluded below this matches the
        # sequential engine's text-mode readline().
        carry = b''
        block_size = FIRST_BLOCK_BYTES
        while remaining > 0 and not past_window:
            block = fid.read(min(block_size, remaining))
            if not block:
                break  # file shorter than the chunk range (e.g. truncated log)
            if b'\r' in block or not block.isascii():
                return None
            remaining -= len(block)
            block_size = BLOCK_BYTES
            pieces = (carry + block).split(b'\n')
            carry = pieces.pop()  # last piece is an incomplete line (or b'')
            for raw in pieces:
                handle_line(raw.decode('latin-1'))
                if past_window:
                    break

        if carry and not past_window:
            # Complete the final line: it continues past `end`, or the file
            # ended without a trailing newline (readline() then returns b'').
            rest = fid.readline()
            if b'\r' in rest or not rest.isascii():
                return None
            handle_line((carry + rest).decode('latin-1'))

    tables = []
    for ii in range(num):
        if row_count[ii] == 0:
            tables.append(None)
        else:
            cd = col_data[ii]
            columns = {_ROW_PLACEHOLDER: pa.nulls(row_count[ii])}
            columns.update((k, cd[k]) for k in col_order[ii])
            tables.append(pa.table(columns))
    return tables


def _indexed_chunk_parse_worker(item: tuple[int, ChunkTask]) -> "tuple[int, list[pa.Table | None] | None]":
    """Run _chunk_parse_worker and return its result with the chunk index, so
    results that arrive out of order can be put back in file order."""
    idx, task = item
    return idx, _chunk_parse_worker(task)


#Revamped message processing class that includes multi-threaded capability
class Parsenator:

    #Takes in the log name and list of parsers.  Parsers process a single line as input
    # and return a list of dictionaries representing successfully parsed data (empty list
    # if nothing successfully parsed)
    #
    #Also takes in a list of column filters (on entry in list for each parser).  Columns filters
    # are lists of column names.  If a column filter is None, all columns are returned.  If a list is specified
    # then only the columns specified will be returned.
    #
    #Note: While 't0_timestamp' is not a required field, the start/end tir can only be applied
    # to messages containing this field.  This means that when applying a time filter messages that
    # do not contain 't0_timestamp' will not properly be filtered.
    def __init__(self, log: str, parser_list: list[Parser], column_filter_list: list[list[str] | None],
                 start_tir: float | None = None, end_tir: float | None = None, num_processes: int = 8,
                 ref_t0: int | None = None, engine: str | None = None) -> None:
        self.log = log
        self.parser_list = parser_list
        self.column_filter_list = column_filter_list
        self.start_tir = start_tir
        self.end_tir = end_tir
        self.num_processes = num_processes
        self.ref_t0 = ref_t0
        # Parse engine selection: None defers to AERIAL_POSTPROC_PARSE_ENGINE / DEFAULT_PARSE_ENGINE
        self.engine = engine

        #Must have a definition for column filters for every parser
        assert(len(self.parser_list)==len(self.column_filter_list))

    @staticmethod
    def apply_time_filter(data,start_tir,end_tir,ref_t0):
        good_indices = []
        finished = False
        max_tir = None

        #Determine if this data has t0_timestamp key
        can_apply_filter = (len(data) > 0 and 't0_timestamp' in data[0].keys() and start_tir is not None and end_tir is not None and ref_t0 is not None)

        if(can_apply_filter):
            #Only apply time filter to data that contains t0 timestamp key
            for ii in range(len(data)):
                current_tir = (data[ii]['t0_timestamp'] - ref_t0) / 1e9

                #Apply filter and determine if we are finished
                if(start_tir <= current_tir and current_tir <= end_tir):
                    good_indices.append(ii)
                elif(current_tir > end_tir):
                    finished = True

                #Keep track of max tir
                if(max_tir is None):
                    max_tir = current_tir
                else:
                    max_tir = max(max_tir,current_tir)
                    
        else:
            #We cannot apply a filter, let all data pass
            good_indices = [ii for ii in range(len(data))]
            finished = False
            max_tir = None

        #Apply filter and return resulting data
        return [data[jj] for jj in range(len(data)) if jj in good_indices], finished, max_tir

    @staticmethod
    def parsing_func(line_list, parser_list, column_filter_list, start_tir, end_tir, ref_t0):
        output_results = [[] for ii in range(len(parser_list))]

        #Process all lines
        for line in line_list:
            for ii,parser in enumerate(parser_list):
                current_column_filter = column_filter_list[ii]
                results = parser(line)
                for res in results:
                    if(current_column_filter is not None):
                        #Down-select only keys that we need
                        temp_dict = {key: val for key, val in res.items() if key in column_filter_list[ii]}
                        output_results[ii].append(temp_dict)
                    else:
                        output_results[ii].append(res)

        #Apply time filter to all results
        finished = False
        max_tir = None
        for ii in range(len(output_results)):
            #Filter results based on time
            output_results[ii],current_finished,current_max_tir = Parsenator.apply_time_filter(output_results[ii],start_tir,end_tir,ref_t0)
            finished = finished or current_finished #We are done if any of the time filters have gone beyond end_tir
            if(current_max_tir is not None):
                if(max_tir is None):
                    max_tir = current_max_tir
                else:
                    max_tir = max(max_tir,current_max_tir)

        return [output_results,finished,max_tir]

    #For each parser in the list, returns a list of dataframes
    # progress_queue - A queue that this thread can put float values between 0 and 100 to indicate progress
    # stop_queue - A queue that this thread checks.  If anything is placed in it, the processing will stop
    #   and return what it has processed thus far
    def _use_chunked_engine(self, progress_queue: "Queue | None", stop_queue: "Queue | None",
                            max_lines: int | None) -> bool:
        # Resolve selection: explicit argument, else environment, else default
        engine = self.engine
        if engine is None:
            engine = os.environ.get('AERIAL_POSTPROC_PARSE_ENGINE', DEFAULT_PARSE_ENGINE)
        engine = engine.lower()

        if engine == 'legacy':
            return False
        if engine not in ('chunked', 'auto'):
            print("WARNING :: unknown parse engine '%s', using legacy"%engine)
            return False

        # The chunked engine must be provably equivalent to the sequential loop.
        # Any condition it cannot reproduce falls back to legacy.
        reasons = []
        if self.ref_t0 is None:
            reasons.append("ref_t0 not established (sequential bootstrap required)")
        if any(cf is None for cf in self.column_filter_list):
            reasons.append("column_filter contains None (unfiltered output)")
        if progress_queue is not None or stop_queue is not None:
            reasons.append("progress/stop queue in use")
        if max_lines is not None:
            reasons.append("max_lines in use")
        if not _pyarrow_supports_chunked():
            reasons.append("pyarrow >= 14 unavailable")

        if reasons:
            # 'auto' falls back silently; an explicit 'chunked' request is noted.
            if engine == 'chunked':
                print("INFO :: chunked engine not applicable (%s); using legacy"%"; ".join(reasons))
            return False
        return True

    def _parse_chunked(self) -> list[pd.DataFrame] | None:
        import pyarrow as pa
        time1 = time.time()
        num_proc = self.num_processes
        num_chunks = max(1, num_proc * 4)
        print(f"Parsing log %s, engine=chunked, num_processes=%i, chunks=%i"%(self.log,num_proc,num_chunks))

        markers = [_parser_marker(p) for p in self.parser_list]

        size = os.path.getsize(self.log)
        bounds = [size * ii // num_chunks for ii in range(num_chunks + 1)]
        tasks = [(self.log, bounds[ii], bounds[ii + 1], self.parser_list,
                  self.column_filter_list, markers,
                  self.start_tir, self.end_tir, self.ref_t0)
                 for ii in range(num_chunks)]

        # Collect results as chunks finish, in any order, and put each back at its
        # file position. Progress is printed here, in this process only, at each
        # new 10% of chunks done, so the lines appear in order.
        results = [None] * num_chunks
        unit, scale = ("GB", 1e9) if size >= 1e9 else ("MB", 1e6)
        def collect(done_iter: Iterable[tuple[int, "list[pa.Table | None] | None"]]) -> None:
            done = 0
            done_bytes = 0
            last_decile = 0
            for idx, tables in done_iter:
                results[idx] = tables
                done += 1
                done_bytes += bounds[idx + 1] - bounds[idx]
                decile = done * 10 // num_chunks
                if decile > last_decile:
                    last_decile = decile
                    print("[%9.3f] Processed %.1f of %.1f %s (%i%%, %i of %i parts)"
                          %(time.time()-time1,done_bytes/scale,size/scale,unit,100*done//num_chunks,done,num_chunks))

        indexed_tasks = list(enumerate(tasks))
        if num_proc <= 1:
            collect(map(_indexed_chunk_parse_worker, indexed_tasks))
        else:
            with Pool(num_proc) as pp:
                collect(pp.imap_unordered(_indexed_chunk_parse_worker, indexed_tasks))

        if any(res is None for res in results):
            print("INFO :: log contains carriage returns or non-ASCII bytes; using legacy engine")
            return None

        # Concatenate per-chunk tables in file order (one output per parser)
        df_list = []
        for ii in range(len(self.parser_list)):
            chunk_tables = [res[ii] for res in results if res[ii] is not None]
            if len(chunk_tables) == 0:
                df_list.append(pd.DataFrame())
                continue
            try:
                tbl = pa.concat_tables(chunk_tables)
            except (pa.ArrowInvalid, pa.ArrowTypeError):
                # Chunks can differ in column order/presence and numeric type (a
                # parser may emit an int in one row flavor, a float in another).
                # Permissive promotion unifies them like pd.DataFrame(list_of_dicts);
                # it requires pyarrow >= 14, which eligibility already guarantees.
                tbl = pa.concat_tables(chunk_tables, promote_options="permissive")
            if tbl.num_columns == 1:
                # Only the placeholder: matches whose filter kept no fields. Build
                # what pd.DataFrame(list_of_empty_dicts) gives: rows, no columns.
                df_list.append(pd.DataFrame(index=pd.RangeIndex(tbl.num_rows),
                                            columns=pd.Index([], dtype=object)))
            else:
                df_list.append(tbl.drop_columns([_ROW_PLACEHOLDER]).to_pandas())

        # Identical post-parse field additions as the sequential engine
        for ii in range(len(df_list)):
            has_t0 = 't0_timestamp' in df_list[ii].columns
            has_start = 'start_timestamp' in df_list[ii].columns
            has_end = 'end_timestamp' in df_list[ii].columns
            if has_t0:
                df_list[ii]['tir'] = (df_list[ii]['t0_timestamp'] - self.ref_t0) / 1e9
            if has_t0 and has_start and has_end:
                df_list[ii]['start_deadline'] = (df_list[ii]['start_timestamp'] - df_list[ii]['t0_timestamp']) / 1000.
                df_list[ii]['end_deadline'] = (df_list[ii]['end_timestamp'] - df_list[ii]['t0_timestamp']) / 1000.
                df_list[ii]['duration'] = df_list[ii]['end_deadline'] - df_list[ii]['start_deadline']

        print("[%9.3f] chunked parse complete (%i chunks, %i parsers)"%(time.time()-time1,num_chunks,len(df_list)))
        return df_list

    def parse(self,progress_queue=None,stop_queue=None,max_lines=None):
        if self._use_chunked_engine(progress_queue,stop_queue,max_lines):
            df_list = self._parse_chunked()
            if df_list is not None:
                return df_list

        time1 = time.time()
        print(f"Parsing log %s, num_processes=%i"%(self.log,self.num_processes))

        NUM_PROCESSES = self.num_processes
        WORKLOADS_PER_RUN = 100
        TOTAL_LINES_PER_WORKLOAD = 100

        with Pool(NUM_PROCESSES) as pp:
            output_results = [[] for ii in range(len(self.parser_list))]

            fid = open(self.log)
            finished = False
            line_idx = 0
            max_tir = None

            current_line_list = []
            current_work_list = []
            while(not finished):
                line = fid.readline()
                line_idx += 1
                line_is_empty = (line == "")

                current_line_list.append(line)

                if(len(current_line_list) >= TOTAL_LINES_PER_WORKLOAD or line_is_empty and len(current_line_list) > 0):
                    #Add this workload to the list
                    current_work_list.append((current_line_list,self.parser_list,self.column_filter_list,self.start_tir,self.end_tir,self.ref_t0))
                    current_line_list = []

                if(len(current_work_list) >= WORKLOADS_PER_RUN or line_is_empty and len(current_work_list) > 0):
                    ##RUN PARSING - We now have enough workloads
                    if(self.ref_t0 is None):
                        #Process sequentially in main thread until we set a ref t0
                        for aa,bb,cc,dd,ee,ff in current_work_list:
                            current_results,current_finished,current_max_tir = Parsenator.parsing_func(aa,bb,cc,dd,ee,ff)

                            #Add these results, and set ref_t0 in the process
                            for ii,result in enumerate(current_results):
                                output_results[ii].extend(result)
                                if(len(output_results[ii]) > 0 and 't0_timestamp' in output_results[ii][0].keys()):
                                    if(self.ref_t0 is None):
                                        self.ref_t0 = output_results[ii][0]['t0_timestamp']
                                    else:
                                        self.ref_t0 = min(self.ref_t0,output_results[ii][0]['t0_timestamp'])

                        if(self.ref_t0 is not None):
                            #Now that we have established a ref_t0, we must apply the time filter on all of the current data
                            # (during the first pass the parsing could not apply the time filter)
                            for ii in range(len(output_results)):
                                output_results[ii],current_finished,current_max_tir = Parsenator.apply_time_filter(output_results[ii],self.start_tir,self.end_tir,self.ref_t0)
                                finished = finished or current_finished
                                if(current_max_tir is not None):
                                    if(max_tir is None):
                                        max_tir = current_max_tir
                                    else:
                                        max_tir = max(max_tir,current_max_tir)

                    else:
                        #Now that ref_t0 is established, we can run multi-threaded processing
                        for result_set in pp.starmap(Parsenator.parsing_func, current_work_list):
                            current_results = result_set[0]
                            current_finished = result_set[1]
                            current_max_tir = result_set[2]
                            for ii,result in enumerate(current_results):
                                output_results[ii].extend(result)

                            finished = finished or current_finished

                            if(current_max_tir is not None):
                                if(max_tir is None):
                                    max_tir = current_max_tir
                                else:
                                    max_tir = max(max_tir,current_max_tir)

                    #Reset the work list
                    current_work_list = []

                #Check our max_lines limit if applicable
                max_lines_processed = (max_lines is not None and line_idx>=max_lines)

                finished = finished or line_is_empty or max_lines_processed

                # Print progress periodically
                if (line_idx % 100000 == 0):
                    time2 = time.time()
                    if(self.end_tir is not None):
                        if(max_tir is None):
                            print("[%9.3f] Processed line %i (??? of %.1fsec)..."%(time2 - time1,line_idx,self.end_tir))
                        else:
                            print("[%9.3f] Processed line %i (%.1f of %.1fsec)..."%(time2 - time1,line_idx,max_tir,self.end_tir))

                            #Note: we can only provide progress if max_tir is specified
                            if(progress_queue is not None):
                                progress_queue.put(100*(max_tir/self.end_tir))
                            if(stop_queue is not None and not stop_queue.empty()):
                                _ = stop_queue.get()
                                return None
                            
                    else:
                        print("[%9.3f] Processed line %i (no end_tir specified)..."%(time2 - time1,line_idx))


            fid.close()

            df_list = [pd.DataFrame(aa) for aa in output_results]

            #Add TIR field if t0_timestamp is in data
            for ii in range(len(df_list)):
                has_t0 = 't0_timestamp' in df_list[ii].columns
                has_start = 'start_timestamp' in df_list[ii].columns
                has_end = 'end_timestamp' in df_list[ii].columns
                if has_t0:
                    #Add Time In Run (TIR) in seconds
                    df_list[ii]['tir'] = (df_list[ii]['t0_timestamp'] - self.ref_t0) / 1e9
                if has_t0 and has_start and has_end:
                    #Add deadlines times and duration in usec
                    df_list[ii]['start_deadline'] = (df_list[ii]['start_timestamp'] - df_list[ii]['t0_timestamp']) / 1000.
                    df_list[ii]['end_deadline'] = (df_list[ii]['end_timestamp'] - df_list[ii]['t0_timestamp']) / 1000.
                    df_list[ii]['duration'] = df_list[ii]['end_deadline'] - df_list[ii]['start_deadline']

            if(progress_queue is not None):
                progress_queue.put(100.0)

        return df_list

    
    #Useful for retrieving the calculated ref_t0 after processing is complete
    def get_ref_t0(self):
        return self.ref_t0


if __name__ == '__main__':
    #UNIT TEST - example with testmac log
    import argparse
    import time
    parser = argparse.ArgumentParser(
        description="Unit test for parsenator"
    )
    parser.add_argument(
        "testmac_log", help="Input testmac log containing MAC.PROCESSING_TIMES message"
    )
    args = parser.parse_args()

    from aerial_postproc.logparse import parse_testmac_times
    start_tir = 0.0
    end_tir = 30.0
    #Example using multiple parsers (each parser running testmac parsing)
    p1 = Parsenator(args.testmac_log,
                    [parse_testmac_times,parse_testmac_times,parse_testmac_times,parse_testmac_times],
                    [None,None,None,None],
                    start_tir,end_tir,num_processes=1)
    p2 = Parsenator(args.testmac_log,
                    [parse_testmac_times,parse_testmac_times,parse_testmac_times,parse_testmac_times],
                    [None,None,None,None],
                    start_tir,end_tir,num_processes=8)

    time1 = time.time()
    data1 = p1.parse()
    time2 = time.time()
    print("Single-threaded processed in %.6f seconds, ref_t0=%i"%((time2 - time1), p1.get_ref_t0()))

    time1 = time.time()
    data2 = p2.parse()
    time2 = time.time()
    print("Multi-threaded processed in %.6f seconds, ref_t0=%s"%((time2 - time1), p2.get_ref_t0()))

    print("Completed parsenator unit test.")
