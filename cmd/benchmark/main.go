package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strconv"

	"batched-benchmark/internal/client"
	"batched-benchmark/internal/metrics"
	"batched-benchmark/internal/workload"
)

func run(args []string) error {
	if len(args) == 0 {
		return errors.New("usage: batched-benchmark {prefill|generate-decode|decode} [-h]")
	}
	mode := args[0]
	fs := flag.NewFlagSet(mode, flag.ContinueOnError)
	var file, out string
	var endpoint, model string
	var headers []string
	var numGPUs int
	var specNArg string
	switch mode {
	case "generate-decode":
		fs.StringVar(&file, "capacity", "workloads/capacity.json", "JSON capacity table")
	case "prefill", "decode":
		file = "decode.json"
		if mode == "prefill" {
			file = "workloads/prefill.json"
		} else {
			fs.StringVar(&specNArg, "spec-n", "", "server draft tokens per round to report (required `int`, 0 if disabled)")
		}
		fs.StringVar(&file, "workload", file, "JSON workload")
		fs.IntVar(&numGPUs, "num-gpus", 0, "number of physical accelerators used for inference (required)")
		fs.StringVar(&endpoint, "endpoint", "", "full completions URL (required)")
		fs.StringVar(&model, "model", "", "model name (omitted by default)")
		fs.Func("header", "HTTP request header 'Name: value' (repeatable)", func(s string) error {
			headers = append(headers, s)
			return nil
		})
		fs.StringVar(&out, "out", "", "new results directory (required)")
	default:
		return fmt.Errorf("unknown command %q", mode)
	}
	if err := fs.Parse(args[1:]); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("unexpected argument %q", fs.Arg(0))
	}
	if mode == "generate-decode" {
		return workload.GenerateDecode(file, os.Stdout)
	}
	if endpoint == "" || out == "" {
		return errors.New("provide -endpoint and -out")
	}
	if numGPUs < 1 {
		return errors.New("provide -num-gpus > 0")
	}
	var specN int
	if mode == "decode" {
		n, err := strconv.Atoi(specNArg)
		if err != nil || n < 0 {
			return errors.New("decode requires -spec-n >= 0 (0 if speculative decoding is disabled)")
		}
		specN = n
	}
	t, err := client.NewTarget(endpoint, model, headers)
	if err != nil {
		return err
	}
	cases, err := workload.Load(file, mode == "prefill")
	if err != nil {
		return err
	}
	f, err := metrics.CreateSummary(out)
	if err != nil {
		return err
	}
	defer f.Close()
	enc := json.NewEncoder(io.MultiWriter(f, os.Stdout))
	failed := false
	for _, c := range cases {
		if mode == "prefill" {
			results, err := t.Prefill(c)
			r := metrics.SummarizePrefill(c, numGPUs, results, err)
			if err := enc.Encode(r); err != nil {
				return err
			}
			failed = failed || !r.Valid
			continue
		}
		results, err := t.Decode(c)
		if err != nil {
			return err
		}
		r := metrics.SummarizeDecode(c, numGPUs, specN, results)
		if err := metrics.SaveEvents(out, c.ID, results); err != nil {
			return err
		}
		if err := enc.Encode(r); err != nil {
			return err
		}
		failed = failed || !r.Valid
	}
	if failed {
		return errors.New("invalid case(s), see summary")
	}
	return nil
}

func main() {
	if err := run(os.Args[1:]); err != nil && !errors.Is(err, flag.ErrHelp) {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
