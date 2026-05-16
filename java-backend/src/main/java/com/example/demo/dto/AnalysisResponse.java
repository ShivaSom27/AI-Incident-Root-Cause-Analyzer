package com.example.demo.dto;

import lombok.Data;
import java.util.List;

@Data
public class AnalysisResponse {
    private String status;
    private String analysis;
    private String fix;
    private List<String> history;
}