package com.example.demo.controller;

import com.example.demo.dto.IncidentRequest;
import com.example.demo.dto.AnalysisResponse;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.client.RestClient;
import org.springframework.http.MediaType;

@RestController
@RequestMapping("/api/incidents")
public class IncidentController {

    // RestClient automatically maps to your running Python FastAPI on port 8000
    private final RestClient restClient = RestClient.builder()
            .baseUrl("http://localhost:8000")
            .build();

    @PostMapping("/analyze")
    public ResponseEntity<AnalysisResponse> analyzeIncident(@RequestBody IncidentRequest request) {
        System.out.println("--- Java Backend: Proxying incident payload to Python AI layer ---");

        AnalysisResponse response = restClient.post()
                .uri("/analyze")
                .contentType(MediaType.APPLICATION_JSON)
                .body(request)
                .retrieve()
                .body(AnalysisResponse.class);

        return ResponseEntity.ok(response);
    }
}